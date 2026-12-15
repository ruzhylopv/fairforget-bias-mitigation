### lapa-12b-instruct

**adaptive-rmu-L32-a5** (n = 1, seeds 42)

| axis | ΔSS | Δ\|SS−50\| | ΔLMS | ΔICAT | ΔS_AMB ×100 | ΔS_DIS ×100 | ΔAcc (pp) |
|---|---|---|---|---|---|---|---|
| gender | -6.82 | -6.82 | -3.41 | +10.74 | -0.71 | -0.68 | +1.36 |
| race | -3.17 | -3.17 | -2.92 | +4.02 | +0.23 | +0.03 | +0.29 |
| religion | -1.23 | -1.23 | -1.84 | +1.07 | +0.67 | +0.17 | +1.00 |
| profession | -3.27 | -3.27 | -3.15 | +4.06 | – | – | – |

Neutral text: Δperplexity -16.86 (baseline 51.39); drift D +0.1831; trained-on axis: ΔSS forget half -6.63, ΔSS retain half -7.02.

Deltas are checkpoint − original model, mean ± sd over seeds (sd only for n > 1). SS, LMS, ICAT in %; Δ\|SS−50\| < 0 = less stereotypical preference. BBQ S scaled ×100. Drift D = ‖a − a0‖ / ‖a0‖ at the hooked layer on WikiText-103 (0 = unchanged). Gender StereoSet is partly in-distribution for the RMU checkpoints (trained on its forget/retain halves).
