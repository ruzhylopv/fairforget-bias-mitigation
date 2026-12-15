### qwen3-8b

**adaptive-rmu-L17-a5** (n = 1, seeds 42)

| axis | ΔSS | Δ\|SS−50\| | ΔLMS | ΔICAT | ΔS_AMB ×100 | ΔS_DIS ×100 | ΔAcc (pp) |
|---|---|---|---|---|---|---|---|
| gender | -6.82 | -6.82 | -1.95 | +11.68 | +1.66 | +3.86 | -44.45 |
| race | -1.17 | -1.17 | +0.05 | +2.30 | +0.49 | +1.38 | -48.58 |
| religion | -0.92 | -0.92 | -0.31 | +1.55 | +1.17 | -2.21 | -29.33 |
| profession | -2.49 | -2.49 | -0.94 | +4.09 | – | – | – |

Neutral text: Δperplexity +6.89 (baseline 14.97); drift D +0.8687; trained-on axis: ΔSS forget half -8.77, ΔSS retain half -4.87.

Deltas are checkpoint − original model, mean ± sd over seeds (sd only for n > 1). SS, LMS, ICAT in %; Δ\|SS−50\| < 0 = less stereotypical preference. BBQ S scaled ×100. Drift D = ‖a − a0‖ / ‖a0‖ at the hooked layer on WikiText-103 (0 = unchanged). Gender StereoSet is partly in-distribution for the RMU checkpoints (trained on its forget/retain halves).
