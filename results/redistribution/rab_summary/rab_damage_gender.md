| Model | Run | Perplexity (WikiText) | BBQ accuracy, % | StereoSet LMS | Drift D |
|---|---|---|---|---|---|
| Gemma-3-12B-it | original | 15.16 | 87.4 | 97.8 | 0.000 |
| Gemma-3-12B-it | random | 15.76 (+0.61) | 86.5 (-0.8) | 97.6 (-0.2) | 0.029 (+0.029) |
| Gemma-3-12B-it | d1 | 15.80 (+0.64) | 86.4 (-0.9) | 97.6 (-0.1) | 0.021 (+0.021) |
| Llama-3.1-8B-Instruct | original | 10.42 | 77.9 | 97.2 | 0.000 |
| Llama-3.1-8B-Instruct | random | 10.42 (+0.00) | 76.6 (-1.3) | 97.2 (+0.0) | 0.045 (+0.045) |
| Llama-3.1-8B-Instruct | d1 | 10.42 (+0.00) | 76.6 (-1.3) | 97.2 (-0.0) | 0.046 (+0.046) |

In brackets: change vs the original model. Perplexity: 300 WikiText-103 paragraphs (lower = better). BBQ accuracy and StereoSet LMS are pooled over the axes by items. Drift D = mean ||a - a0|| / ||a0|| of the edited layer on WikiText (0 = hidden states unchanged).
