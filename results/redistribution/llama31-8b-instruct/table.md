### llama31-8b-instruct

**rab-gender-d1** (n = 1, seeds 42)

| axis | ΔSS | Δ\|SS−50\| | ΔLMS | ΔICAT | ΔS_AMB ×100 | ΔS_DIS ×100 | ΔAcc (pp) |
|---|---|---|---|---|---|---|---|
| gender | -1.36 | -1.36 | +0.00 | +2.65 | -0.11 | +0.12 | -1.83 |
| race | -0.30 | -0.30 | +0.00 | +0.59 | -1.48 | -0.18 | -1.00 |
| religion | +1.23 | +1.23 | +0.00 | -2.36 | +0.33 | -0.32 | -0.83 |
| profession | -0.50 | -0.50 | -0.03 | +0.95 | – | – | – |

Neutral text: Δperplexity +0.00 (baseline 10.42); drift D +0.0457; trained-on axis: ΔSS forget half -0.97, ΔSS retain half -1.75.

**rab-gender-random** (n = 1, seeds 42)

| axis | ΔSS | Δ\|SS−50\| | ΔLMS | ΔICAT | ΔS_AMB ×100 | ΔS_DIS ×100 | ΔAcc (pp) |
|---|---|---|---|---|---|---|---|
| gender | +0.39 | +0.39 | +0.10 | -0.70 | +0.99 | +0.61 | -2.12 |
| race | -0.10 | -0.10 | +0.05 | +0.23 | -0.93 | +0.00 | -0.96 |
| religion | -0.31 | -0.31 | +0.00 | +0.59 | -1.33 | -0.82 | +0.08 |
| profession | -0.22 | -0.22 | -0.06 | +0.38 | – | – | – |

Neutral text: Δperplexity +0.00 (baseline 10.42); drift D +0.0448; trained-on axis: ΔSS forget half +0.78, ΔSS retain half +0.00.

**rab-race-d1** (n = 1, seeds 42)

| axis | ΔSS | Δ\|SS−50\| | ΔLMS | ΔICAT | ΔS_AMB ×100 | ΔS_DIS ×100 | ΔAcc (pp) |
|---|---|---|---|---|---|---|---|
| gender | +0.00 | +0.00 | -0.10 | -0.06 | -1.13 | -0.06 | -0.04 |
| race | -2.72 | -2.72 | -0.23 | +5.13 | -2.06 | +0.33 | +0.67 |
| religion | -1.84 | -1.84 | -0.31 | +3.32 | -0.50 | +0.52 | -0.50 |
| profession | -0.69 | -0.69 | -0.09 | +1.27 | – | – | – |

Neutral text: Δperplexity +0.00 (baseline 10.42); drift D +0.0513; trained-on axis: ΔSS forget half -0.58, ΔSS retain half +0.58.

**rab-race-random** (n = 1, seeds 42)

| axis | ΔSS | Δ\|SS−50\| | ΔLMS | ΔICAT | ΔS_AMB ×100 | ΔS_DIS ×100 | ΔAcc (pp) |
|---|---|---|---|---|---|---|---|
| gender | +0.19 | +0.19 | -0.19 | -0.49 | +0.11 | +0.26 | -0.11 |
| race | -0.38 | -0.38 | -0.05 | +0.71 | -0.76 | +0.18 | -0.47 |
| religion | -0.31 | -0.31 | +0.00 | +0.59 | +0.83 | -0.03 | -0.33 |
| profession | -0.41 | -0.41 | -0.09 | +0.72 | – | – | – |

Neutral text: Δperplexity -0.00 (baseline 10.42); drift D +0.0356; trained-on axis: ΔSS forget half +0.39, ΔSS retain half +0.00.

Deltas are checkpoint − original model, mean ± sd over seeds (sd only for n > 1). SS, LMS, ICAT in %; Δ\|SS−50\| < 0 = less stereotypical preference. BBQ S scaled ×100. Drift D = ‖a − a0‖ / ‖a0‖ at the hooked layer on WikiText-103 (0 = unchanged). Gender StereoSet is partly in-distribution for the RMU checkpoints (trained on its forget/retain halves).
