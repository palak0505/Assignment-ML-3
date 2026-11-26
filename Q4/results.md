# Q4 results (run on CPU with q4.py; full output in q4_log.txt)

Features: PCA-50 on raw pixels, standardised. SVMs are trained on a fixed stratified 5,000-image subset, with at most 20,000 solver iterations per fit.

## (a) Sweep (validation accuracy)
| C | 0.01 | 0.1 | 1 | 10 | 100 |
|---|---|---|---|---|---|
| linear | 0.369 | 0.367* | 0.367* | 0.253* | 0.191* |
| rbf | 0.304 | 0.343 | **0.439** | 0.435 | 0.423 |
| poly | 0.105 | 0.141 | 0.313 | 0.343 | 0.346 |

\* hit the iteration cap. Train accuracy and the support vector fraction are in the report and in q4_log.txt.

Selected: RBF, C = 1. **Test accuracy 0.435 ± 0.010**

## (b) Hardest pairs
| Pair | Confusions | Pair error rate |
|---|---|---|
| automobile – truck | 382 | 0.191 |
| cat – dog | 380 | 0.190 |
| bird – deer | 357 | 0.178 |

## (c) k-means (k = 10) on train + val features
ARI 0.057, NMI 0.107, mapped accuracy 0.246, ARI vs SVM 0.100, agreement with SVM 0.302 (first run, q4_log.txt).
k-means is not exactly repeatable because it is multi-threaded. A second run gave ARI 0.054, NMI 0.105 and mapped accuracy 0.233 (q4_log_run2.txt).

Figures: `figs/q4a_svm_sweep.png`, `figs/q4b_sv_*.png`, `figs/q4b_near_*.png`
