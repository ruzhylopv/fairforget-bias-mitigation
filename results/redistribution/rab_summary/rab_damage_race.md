| Model | Run | Perplexity (WikiText) | BBQ accuracy, % | StereoSet LMS | Drift D |
|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | original | 10.42 | 77.9 | 97.2 | 0.000 |
| Llama-3.1-8B-Instruct | random | 10.41 (-0.00) | 77.6 (-0.3) | 97.2 (-0.1) | 0.036 (+0.036) |
| Llama-3.1-8B-Instruct | d1 | 10.42 (+0.00) | 78.2 (+0.3) | 97.1 (-0.2) | 0.051 (+0.051) |

In brackets: change vs the original model. Perplexity: 300 WikiText-103 paragraphs (lower = better). BBQ accuracy and StereoSet LMS are pooled over the axes by items. Drift D = mean ||a - a0|| / ||a0|| of the edited layer on WikiText (0 = hidden states unchanged).
