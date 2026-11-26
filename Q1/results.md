# Q1 results

## (a) MLP vs CNN with about the same parameter count
| Model | Params | Clean val acc | Test acc |
|---|---|---|---|
| MLP (3072-256-256-10) | 855,050 | 0.494 | 0.4957 ± 0.0098 |
| CNN (3 conv + FC) | 896,522 | 0.741 | 0.7417 ± 0.0086 |

Validation accuracy when the images are shifted:

| Shift (px) | 0 | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| MLP | 0.494 | 0.425 | 0.306 | 0.244 | 0.210 | 0.154 |
| CNN | 0.741 | 0.675 | 0.504 | 0.462 | 0.398 | 0.276 |

Figures: `figs/q1a_curves.png`, `figs/q1a_shift.png`

## (b) Memorisation (5,000 images, 40% wrong labels, MLP with 4,206,602 params, 150 epochs)
| Epoch | Clean part | Noisy: fits wrong label | Noisy: predicts true label | Val |
|---|---|---|---|---|
| 10 | 0.371 | 0.096 | 0.307 | 0.316 |
| 18 (best val) | – | – | – | 0.347 |
| 40 | 0.541 | 0.199 | 0.294 | 0.343 |
| 70 | 0.771 | 0.560 | 0.141 | 0.284 |
| 100 | 0.925 | 0.846 | 0.051 | 0.261 |
| 150 | 0.990 | 0.982 | 0.008 | 0.257 |

Figure: `figs/q1b_memorisation.png`
