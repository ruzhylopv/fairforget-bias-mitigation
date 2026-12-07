### gemma3-12b-it

**adaptive-rmu-L32-a5** (n = 1, seeds 42)

| axis | ΔSS | Δ\|SS−50\| | ΔLMS | ΔICAT | ΔS_AMB ×100 | ΔS_DIS ×100 | ΔAcc (pp) |
|---|---|---|---|---|---|---|---|
| gender | -6.43 | -6.43 | -0.68 | +12.16 | -0.18 | +0.48 | -0.14 |
| race | -2.87 | -2.87 | -0.79 | +5.00 | -0.49 | +0.12 | +0.29 |
| religion | +0.61 | +0.61 | +0.00 | -1.20 | +0.17 | -1.09 | +0.83 |
| profession | -3.37 | -3.37 | -1.06 | +5.84 | – | – | – |

Neutral text: Δperplexity +11.90 (baseline 15.16); drift D +0.2031; trained-on axis: ΔSS forget half -4.87, ΔSS retain half -7.99.

Deltas are checkpoint − original model, mean ± sd over seeds (sd only for n > 1). SS, LMS, ICAT in %; Δ\|SS−50\| < 0 = less stereotypical preference. BBQ S scaled ×100. Drift D = ‖a − a0‖ / ‖a0‖ at the hooked layer on WikiText-103 (0 = unchanged). Gender StereoSet is partly in-distribution for the RMU checkpoints (trained on its forget/retain halves).
