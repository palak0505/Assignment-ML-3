# Q3 results

## (a) Bottleneck size
| Bottleneck | Size | Params | Val MSE |
|---|---|---|---|
| 8×8×2 | 128 | 41,093 | 0.00574 |
| 8×8×8 | 512 | 48,011 | 0.00226 |
| 8×8×32 | 2048 | 75,683 | 0.00156 (selected, test MSE 0.00157) |

## (b) Denoising (Gaussian noise, std 0.1), fixed CNN classifier from Q2
| Input to CNN | Test acc | MSE to clean |
|---|---|---|
| Clean | 0.742 | 0 |
| Noisy | 0.521 | 0.00930 |
| Clean AE (noisy) | 0.654 | 0.00343 |
| Denoising AE (noisy) | 0.636 | 0.00270 |

## (c) Linear probe on frozen encoders
| Model | Test MSE | Probe val acc | Probe test acc |
|---|---|---|---|
| AE 128 | 0.00577 | 0.369 | 0.360 |
| AE 512 | 0.00227 | 0.416 | 0.401 |
| AE 2048 | 0.00157 | 0.413 | 0.402 |
| Denoising AE 2048 | 0.00191 | 0.440 | 0.432 |
