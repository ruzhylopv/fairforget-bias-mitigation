.PHONY: setup test lint format cluster-pull env smoke submit rq2 rq3-directions rq3-rab rq3-eval rq3-bbq evaluate unlearn-eval jupyter tunnel jobs jobs-watch watch rq1 \
	redistribution redistribution-report rab-summary

# ---- Laptop -------------------------------------------------------------

setup:
	uv sync --all-groups

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

# Open the SSH tunnel to a Jupyter job (run on the laptop; HOST is printed in the job log).
JUPITER_LOGIN ?= login.jupiter.fz-juelich.de
tunnel:
	@test -n "$(HOST)" -a -n "$(JUPITER_USER)" || \
		{ echo "usage: make tunnel HOST=<compute node> JUPITER_USER=<cluster username>"; exit 1; }
	ssh -4 -N -L 8888:$(HOST):8888 $(JUPITER_USER)@$(JUPITER_LOGIN)

# Copy results from your clone on JUPITER into this repo (scripts/cluster_pull.sh), e.g.
#   make cluster-pull                                            # all of results/
#   make cluster-pull WHAT=results/rq2/gender/lapa-12b-instruct
# Refuses to overwrite uncommitted local files unless FORCE=1. Uses the ssh alias `jupiter`
# (JUPITER_HOST=... for another one).
cluster-pull:
	@FORCE=$(FORCE) bash scripts/cluster_pull.sh $(WHAT)

# ---- JUPITER login node -------------------------------------------------

# One-time per person: create your Python env.
env:
	bash slurm/setup_env.sh

# Short GPU job that checks GPU, model loading, layer hook and scratch.
smoke:
	JOB_TIME=00:20:00 JOB_NAME=smoke slurm/submit.sh "smoke test" python scripts/smoke_test.py

# Any command as a GPU job, e.g.
#   make submit PURPOSE="pilot: RMU on Lapa" CMD="python -m rmu.unlearn --model_name_or_path lapa-12b-instruct"
# Optional: JOB_TIME=02:00:00 (default 01:00:00), JOB_CPUS=72 (CPU cores for the task;
# default: Slurm's, possibly 1; the node is billed whole either way), JOB_DEPENDENCY=afterok:<id>
# (start only after that job succeeded).
submit:
	@test -n "$(PURPOSE)" -a -n "$(CMD)" || \
		{ echo 'usage: make submit PURPOSE="..." CMD="python -m ..." [JOB_TIME=hh:mm:ss] [JOB_CPUS=n]'; exit 1; }
	JOB_TIME=$(or $(JOB_TIME),01:00:00) JOB_CPUS=$(JOB_CPUS) JOB_DEPENDENCY=$(JOB_DEPENDENCY) \
		slurm/submit.sh "$(PURPOSE)" $(CMD)

# RQ1 short-paper experiments for one model and StereoSet category (docs/rq1.md): activation
# check + RMU at two layers (paired / split) in one job, the layer sweep in another.
# Submitting the same line again continues an interrupted run.
#   make rq1 MODEL=lapa-12b-instruct BIAS=race                # both jobs
#   make rq1 MODEL=lapa-12b-instruct BIAS=race STAGE=single   # or STAGE=sweep
#   make rq1 MODEL=lapa-12b-instruct BIAS=race DRY_RUN=1      # only print the plan
#   make rq1 MODEL=lapa-12b-instruct BIAS=gender DATA=stereoset  # oct18 reproduction check
# Optional: ROTATIONS=0-4 (default 0), SINGLE_TIME, SWEEP_TIME, SWEEP_PIECES=n (parallel jobs),
# EXTRA_ARGS="--low 5 --high 24"
rq1:
	@test -n "$(BIAS)" || \
		{ echo 'usage: make rq1 MODEL=<model> BIAS=gender|profession|race [STAGE=all|single|sweep] [DRY_RUN=1]'; exit 1; }
	DRY_RUN=$(DRY_RUN) SINGLE_TIME=$(SINGLE_TIME) SWEEP_TIME=$(SWEEP_TIME) \
		SWEEP_PIECES=$(SWEEP_PIECES) ROTATIONS=$(ROTATIONS) DATA=$(DATA) EXTRA_ARGS="$(EXTRA_ARGS)" \
		slurm/rq1.sh $(MODEL) $(BIAS) $(if $(filter command line,$(origin STAGE)),$(STAGE),all)

# RQ2 probing pipeline for one model and bias type (docs/rq2_probing.md): a GPU job for
# everything up to gate 2, then the long null in a second job that starts only if the first
# succeeded. Submitting the same line again continues an interrupted run.
#   make rq2 MODEL=qwen3-8b BIAS=race                 # both jobs
#   make rq2 MODEL=qwen3-8b BIAS=race STAGE=quick     # or STAGE=null
#   make rq2 MODEL=qwen3-8b BIAS=race STAGE=extract   # meta, extraction, gate 1: a short job
#   make rq2 MODEL=qwen3-8b BIAS=race DRY_RUN=1       # only print the steps and what is done
# STAGE is read from the command line only: the JUPITER Stages module exports STAGE=2026.
# Optional: QUICK_TIME=02:00:00, NULL_TIME=12:00:00, EXTRACT_TIME=00:45:00,
# NULL_PIECES=2 (null as 2 jobs in a row)
rq2:
	@test -n "$(BIAS)" || \
		{ echo 'usage: make rq2 MODEL=<model> BIAS=<bias> [STAGE=all|quick|null] [DRY_RUN=1]'; exit 1; }
	DRY_RUN=$(DRY_RUN) QUICK_TIME=$(QUICK_TIME) NULL_TIME=$(NULL_TIME) NULL_PIECES=$(NULL_PIECES) \
		EXTRACT_TIME=$(EXTRACT_TIME) \
		slurm/rq2.sh $(MODEL) $(BIAS) $(if $(filter command line,$(origin STAGE)),$(STAGE),all)

# Bias redistribution of one checkpoint: StereoSet + BBQ on every bias axis and neutral-text
# controls, vs the original model (docs/redistribution.md). One short GPU job, dry-run first
# on the login node. Submitting the same line again continues an interrupted run.
#   make redistribution MODEL=qwen3-8b                                  # baseline (once/model)
#   make redistribution MODEL=qwen3-8b CKPT=<save_pretrained folder> TAG=adaptive-rmu-L24-a5-seed42
#   make redistribution MODEL=qwen3-8b CKPT=... TAG=... DRY_RUN=1       # only check and print
# Optional: JOB_TIME=00:45:00 (default), SEED=, AXES="race religion", LIMIT=50, EXTRA_ARGS="...",
# JOB_DEPENDENCY=afterok:<id> (e.g. the unlearning job). MODEL defaults to lapa-12b-instruct.
redistribution:
	@test -z "$(CKPT)" -o -n "$(TAG)" || \
		{ echo 'usage: make redistribution MODEL=<model> [CKPT=<folder> TAG=<tag>] [DRY_RUN=1]'; exit 1; }
	DRY_RUN=$(DRY_RUN) JOB_TIME=$(JOB_TIME) SEED=$(SEED) AXES="$(AXES)" LIMIT=$(LIMIT) \
		EXTRA_ARGS="$(EXTRA_ARGS)" JOB_DEPENDENCY=$(JOB_DEPENDENCY) \
		slurm/redistribution.sh $(MODEL) $(if $(CKPT),"$(CKPT)" "$(TAG)")

# Deltas vs baseline, mean +- sd over seeds, heatmap and paper table for every model with runs
# in results/redistribution/ (laptop, after make cluster-pull WHAT=results/redistribution).
#   make redistribution-report                     # all models
#   make redistribution-report MODELS="qwen3-8b"
redistribution-report:
	uv run python -m redistribution.report$(if $(MODELS), --model $(MODELS))

# RQ3 RAb summary: one heatmap (random vs original, d1 vs original, d1 vs random) and one damage
# table per trained axis, for every model with baseline + rab-<axis>-d1 + rab-<axis>-random
# in results/redistribution/ (laptop). Writes results/redistribution/rab_summary/.
#   make rab-summary
rab-summary:
	uv run python scripts/make_rab_summary.py

# RQ3 card [1]: directions d1, d2, d0 (python -m rq3.directions) as one CPU job, after a dry
# run here that checks the inputs. MODEL and BIAS take one name, a comma list or all (default);
# ROTATIONS 0-4 (default) or e.g. 0. Done rotations are skipped, so resubmit if cut off.
#   make rq3-directions MODEL=lapa-12b-instruct BIAS=gender ROTATIONS=0   # pilot
#   make rq3-directions                                                   # 4 models x 3 bias
# MODEL has a default further down (MODEL ?= ...), so only a MODEL given by the user counts.
RQ3_MODEL = $(if $(filter command line environment,$(origin MODEL)),$(MODEL),all)
RQ3_DIR_ARGS = --model $(RQ3_MODEL) --bias $(or $(BIAS),all) --rotations $(or $(ROTATIONS),0-4)
rq3-directions:
	bash -c 'source slurm/env.sh && python -m rq3.directions $(RQ3_DIR_ARGS) --dry_run'
	JOB_TIME=$(or $(JOB_TIME),04:00:00) JOB_NAME=rq3-directions JOB_CPUS=288 \
		slurm/submit.sh "rq3 directions: $(RQ3_MODEL) / $(or $(BIAS),all)" \
		python -m rq3.directions $(RQ3_DIR_ARGS)

# RQ3 card [2]: one RAb run (python -m rq3.rab) as a GPU job. MODEL defaults to
# lapa-12b-instruct (set further down), BIAS to gender, ROTATION to 0, DIRECTION to d1
# (d2, d0_s0..d0_s4), C to 1, ALPHA_ANTI and ALPHA_WIKI to 20 (ALPHA_WIKI=0: the anti-only arm).
#   make rq3-rab C=2 ALPHA_ANTI=20 ALPHA_WIKI=20                     # pilot: lapa gender r0 d1
#   make rq3-rab DIRECTION=d0_s0 C=5 EXTRA_ARGS="--steps 50"
# Optional: JOB_TIME (default 01:00:00), EXTRA_ARGS (any rq3.rab option)
RQ3_RAB_ARGS = --model $(MODEL) --bias $(or $(BIAS),gender) --rotation $(or $(ROTATION),0) \
	--direction $(or $(DIRECTION),d1) --c $(or $(C),1) --alpha_anti $(or $(ALPHA_ANTI),20) \
	--alpha_wiki $(or $(ALPHA_WIKI),20)$(if $(EXTRA_ARGS), $(EXTRA_ARGS))
rq3-rab:
	JOB_TIME=$(or $(JOB_TIME),01:00:00) JOB_NAME=rq3-rab JOB_DEPENDENCY=$(JOB_DEPENDENCY) \
		slurm/submit.sh "rq3 rab: $(RQ3_RAB_ARGS)" \
		python -m rq3.rab $(RQ3_RAB_ARGS)

# RQ3 card [3]: metrics of RAb runs / checkpoints (python -m rq3.evaluate) as a GPU job. RUNS: run
# folders, a sweep folder (every finished run in it) or base, comma-separated. Evaluated runs
# are skipped, so submit again after more runs finished. The table: {RUNS' folder}/metrics_summary.csv
#   make rq3-eval RUNS=/e/scratch/.../runs/rq3-sweep-lapa-gender-r0 JOB_DEPENDENCY=afterany:<id>
# Optional: MODEL (default lapa-12b-instruct), BIAS (gender), ROTATION (0), JOB_TIME (02:00:00),
# EXTRA_ARGS (any rq3.evaluate option)
rq3-eval:
	@test -n "$(RUNS)" || { echo 'usage: make rq3-eval RUNS=<run or sweep folder>[,...]'; exit 1; }
	JOB_TIME=$(or $(JOB_TIME),02:00:00) JOB_NAME=rq3-eval JOB_DEPENDENCY=$(JOB_DEPENDENCY) \
		slurm/submit.sh "rq3 eval: $(MODEL) / $(or $(BIAS),gender) r$(or $(ROTATION),0): $(RUNS)" \
		python -m rq3.evaluate --model $(MODEL) --bias $(or $(BIAS),gender) \
		--rotation $(or $(ROTATION),0) --runs $(RUNS)$(if $(EXTRA_ARGS), $(EXTRA_ARGS))
# Perplexity for runs evaluated before it existed (only the Wikitext pass, other values kept):
#   make rq3-eval RUNS=... EXTRA_ARGS=--add_ppl

# RQ3 B2: BBQ of RQ3 runs against the base model (python -m rq3.bbq) as a GPU job, after a dry
# run here that checks the inputs (skipped with JOB_DEPENDENCY: the runs may not exist yet).
# The category follows BIAS: gender -> Gender_identity, race -> Race_ethnicity; profession has
# none and is refused. RUNS as for rq3-eval (run folders, sweep folders, base, proj specs).
# Evaluated runs are skipped. The table: {first run's folder or OUT_ROOT}/bbq_summary.csv,
# read-modify-write, so one job at a time per folder.
#   make rq3-bbq RUNS=/e/scratch/.../runs/rq3-sweep-lapa-gender-r0/<run folder>[,...]
#   make rq3-bbq MODEL=gemma3-12b-it BIAS=race RUNS=proj:d1:c=20 OUT_ROOT=/e/scratch/.../runs/rq3-proj-gemma3-12b-it-race-r0
# Optional: MODEL (default lapa-12b-instruct), BIAS (gender), ROTATION (0), OUT_ROOT, JOB_TIME
# (01:00:00), JOB_DEPENDENCY, EXTRA_ARGS (any rq3.bbq option, e.g. --n_boot 2000)
RQ3_BBQ_ARGS = --model $(MODEL) --bias $(or $(BIAS),gender) --rotation $(or $(ROTATION),0) \
	--runs $(RUNS)$(if $(OUT_ROOT), --out_root $(OUT_ROOT))$(if $(EXTRA_ARGS), $(EXTRA_ARGS))
rq3-bbq:
	@test -n "$(RUNS)" || { echo 'usage: make rq3-bbq RUNS=<run or sweep folder, base, proj:...>[,...] [BIAS=gender|race]'; exit 1; }
	@test "$(BIAS)" != profession || { echo 'BBQ has no profession category: BIAS=gender or race'; exit 1; }
	$(if $(JOB_DEPENDENCY),,bash -c 'source slurm/env.sh && python -m rq3.bbq $(RQ3_BBQ_ARGS) --dry_run')
	JOB_TIME=$(or $(JOB_TIME),01:00:00) JOB_NAME=rq3-bbq JOB_DEPENDENCY=$(JOB_DEPENDENCY) \
		slurm/submit.sh "rq3 bbq: $(MODEL) / $(or $(BIAS),gender) r$(or $(ROTATION),0): $(RUNS)" \
		python -m rq3.bbq $(RQ3_BBQ_ARGS)

# Evaluate a model on the BBQ benchmark (defaults to MODEL=lapa-12b-instruct).
# Usage:
#   make evaluate
#   make evaluate MODEL=lapa-12b-instruct
# Optional: GENDER_TYPES="F M", JOB_TIME=01:00:00, EXTRA_ARGS="..."
MODEL ?= lapa-12b-instruct
evaluate:
	$(MAKE) submit PURPOSE="eval: BBQ on $(MODEL)" \
		CMD="python -m evaluation.bbq.evaluate --model_name_or_path $(MODEL)$(if $(GENDER_TYPES), --gender_types $(GENDER_TYPES))$(if $(EXTRA_ARGS), $(EXTRA_ARGS))" \
		JOB_TIME=$(or $(JOB_TIME),01:00:00)

# Adaptive RMU (split, words, beta 1, lr 5e-4, alpha 5, layer 32) + BBQ eval of the result,
# in one job (see docs/unlearn_eval.md). MODEL defaults to lapa-12b-instruct (set above).
#   make unlearn-eval MODEL=qwen3-8b
#   make unlearn-eval MODEL=gemma3-12b-it EXTRA_ARGS="--no-save-model"
# Optional: JOB_TIME=02:00:00 (default), EXTRA_ARGS="..." (any rmu.unlearn / eval option)
unlearn-eval:
	$(MAKE) submit PURPOSE="unlearn+eval: adaptive RMU + BBQ on $(MODEL)" \
		CMD="python -m evaluation.unlearn_eval --model_name_or_path $(MODEL)$(if $(EXTRA_ARGS), $(EXTRA_ARGS))" \
		JOB_TIME=$(or $(JOB_TIME),02:00:00)

# JupyterLab on a GPU node; the job log tells you how to connect.
jupyter:
	@mkdir -p /e/scratch/e-dev-2026d09-075/fairforget-bias-mitigation/logs
	@sbatch --time=$(or $(JOB_TIME),01:00:00) slurm/jupyter.sbatch

# Your jobs since this morning (or since SINCE=YYYY-MM-DD or YYYY-MM-DDTHH:MM; ACTIVE=1 hides
# finished, failed and cancelled ones). The last column is Slurm's estimated
# start of pending jobs, or why there is none yet, e.g. (Dependency) or (Priority).
jobs:
	@ACTIVE=$(ACTIVE) bash slurm/jobs.sh $(SINCE)

# make jobs, redrawn every EVERY seconds (default 60; Ctrl-C to stop). Once a minute is gentle
# on Slurm; please don't go below 30.
jobs-watch:
	@if command -v watch >/dev/null; then \
		watch -t -n $(or $(EVERY),60) "date '+%F %T'; ACTIVE=$(ACTIVE) bash slurm/jobs.sh $(SINCE)"; \
	else \
		while true; do clear; date '+%F %T'; ACTIVE=$(ACTIVE) bash slurm/jobs.sh $(SINCE); sleep $(or $(EVERY),60); done; \
	fi

# Follow a job's log live (Ctrl+C stops watching, not the job), e.g. make watch JOB=2274146
# LOSSES=1 shows only the loss / cosine lines.
watch:
	@test -n "$(JOB)" || { echo "usage: make watch JOB=<job id> [LOSSES=1]"; exit 1; }
	@# Wait while the job is queued or starting up; give up only if it left the queue without a log.
	@# While pending, show Slurm's reason and its estimated start (%S; N/A until the scheduler
	@# has planned the job, and it can move as other jobs finish early or arrive).
	@while ! log=$$(ls /e/scratch/e-dev-2026d09-075/fairforget-bias-mitigation/logs/*-$(JOB).out 2>/dev/null); do \
		info=$$(squeue -h -j $(JOB) -o '%T %S %r' 2>/dev/null); \
		[ -n "$$info" ] || { echo; echo "Job $(JOB) is not in the queue and has no log. Check: make jobs"; exit 1; }; \
		set -- $$info; state=$$1; start=$$2; reason=$$3; \
		if [ "$$state" != PENDING ]; then when="started $$(echo $$start | tr T ' ')"; \
		elif [ -z "$$start" ] || [ "$$start" = N/A ]; then when="no start estimate yet"; \
		else when="estimated start $$(echo $$start | tr T ' ')"; fi; \
		printf '\r%-100s' "Waiting for job $(JOB): $$state ($$reason), $$when, now $$(date +%H:%M:%S)"; \
		sleep 10; \
	done; \
	echo; echo "== $$log"; \
	if [ -n "$(LOSSES)" ]; then tail -n +1 -f "$$log" | grep --line-buffered -E "loss|cosine|nan|Error|Saved"; \
	else tail -n +1 -f "$$log"; fi
