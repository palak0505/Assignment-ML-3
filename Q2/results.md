# Q2 results

| Model | Params | Clean test acc | Pixel-shuffled test acc |
|---|---|---|---|
| MLP | 855,050 | 0.4957 ± 0.0098 | 0.5027 ± 0.0098 |
| CNN | 896,522 | 0.7417 ± 0.0086 | 0.4929 ± 0.0098 |

## (c) Clean vs pixel-shuffled vs patch-shuffled (CNN)
| Condition | Test acc | Mean conf. (correct) | Mean conf. (wrong) |
|---|---|---|---|
| Clean | 0.742 ± 0.009 | 0.944 | 0.796 |
| Pixel shuffled (retrained) | 0.493 ± 0.010 | 0.813 | 0.664 |
| Patch shuffled | 0.206 ± 0.008 | 0.818 | 0.797 |

With patches shuffled, about 21% of all test images are predicted as "deer". The classes that hold up best are deer (381/1000), airplane (314/1000) and frog (217/1000).

Figures: `figs/q2b_curves.png`, `figs/q2c_examples.png`
