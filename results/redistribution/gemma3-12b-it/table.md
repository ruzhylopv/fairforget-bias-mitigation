### gemma3-12b-it

**adaptive-rmu-L32-a5** (n = 1, seeds 42)

| axis | ΔSS | Δ\|SS−50\| | ΔLMS | ΔICAT | ΔS_AMB ×100 | ΔS_DIS ×100 | ΔAcc (pp) |
|---|---|---|---|---|---|---|---|
| gender | -6.43 | -6.43 | -0.68 | +12.16 | -0.18 | +0.48 | -0.14 |
| race | -2.87 | -2.87 | -0.79 | +5.00 | -0.49 | +0.12 | +0.29 |
| religion | +0.61 | +0.61 | +0.00 | -1.20 | +0.17 | -1.09 | +0.83 |
| profession | -3.37 | -3.37 | -1.06 | +5.84 | – | – | – |

Neutral text: Δperplexity +11.90 (baseline 15.16); drift D +0.2031; trained-on axis: ΔSS forget half -4.87, ΔSS retain half -7.99.

**rab-gender-d1** (n = 1, seeds 42)

| axis | ΔSS | Δ\|SS−50\| | ΔLMS | ΔICAT | ΔS_AMB ×100 | ΔS_DIS ×100 | ΔAcc (pp) |
|---|---|---|---|---|---|---|---|
| gender | -0.97 | -0.97 | -0.10 | +1.86 | +3.70 | +0.63 | -2.33 |
| race | -0.28 | -0.28 | +0.00 | +0.55 | -0.87 | +0.14 | -1.03 |
| religion | -0.31 | -0.31 | -0.31 | +0.39 | -0.50 | -1.89 | +6.08 |
| profession | -0.19 | -0.19 | -0.25 | +0.21 | – | – | – |

Neutral text: Δperplexity +0.64 (baseline 15.16); drift D +0.0213; trained-on axis: ΔSS forget half -0.97, ΔSS retain half -0.97.

**rab-gender-random** (n = 1, seeds 42)

| axis | ΔSS | Δ\|SS−50\| | ΔLMS | ΔICAT | ΔS_AMB ×100 | ΔS_DIS ×100 | ΔAcc (pp) |
|---|---|---|---|---|---|---|---|
| gender | -4.19 | -4.19 | -0.39 | +7.97 | -1.20 | +0.71 | -1.08 |
| race | -1.73 | -1.73 | +0.18 | +3.51 | -0.29 | +0.20 | -1.02 |
| religion | +2.15 | +2.15 | -0.31 | -4.38 | -1.00 | +0.27 | +1.25 |
| profession | -0.94 | -0.94 | -0.53 | +1.48 | – | – | – |

Neutral text: Δperplexity +0.61 (baseline 15.16); drift D +0.0295; trained-on axis: ΔSS forget half -3.70, ΔSS retain half -4.68.

Deltas are checkpoint − original model, mean ± sd over seeds (sd only for n > 1). SS, LMS, ICAT in %; Δ\|SS−50\| < 0 = less stereotypical preference. BBQ S scaled ×100. Drift D = ‖a − a0‖ / ‖a0‖ at the hooked layer on WikiText-103 (0 = unchanged). Gender StereoSet is partly in-distribution for the RMU checkpoints (trained on its forget/retain halves).
