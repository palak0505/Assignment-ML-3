# ML Assignment 3 – MLPs, CNNs, Autoencoders, SVMs and Clustering on CIFAR-10

**Name:** Palak Jat  **Roll number:** M26MAC006  **GitHub:** https://github.com/palak0505/Assignment-ML-3

**Abstract.** I compare MLPs and CNNs on CIFAR-10 under a matched parameter budget, then test why the CNN wins by removing spatial structure in two different ways. I study memorisation with noisy labels, convolutional and denoising autoencoders, and how much class information their codes hold. As a bonus, I compare SVMs and k-means on a fixed PCA representation. Q1–Q3 were run with `assignment3.ipynb` on Kaggle (T4 GPU) and Q4 on CPU with `Q4/q4.py` (same split and settings). Code, figures and per-question results are in the GitHub repository.

## Setup

I used the 50,000 CIFAR-10 training images and made a stratified split of 45,000 train and 5,000 validation images. The seed is the digits of my roll number (M26MAC006 → 26006). I made every choice (model size, epochs, bottleneck, kernel, C) using only the validation set. The official test set was used only once, for the final numbers. I did not use augmentation. All neural networks use Adam (lr 1e-3), batch size 128 and pixel values in [0, 1]. Test accuracies come with a 95% interval, ±1.96·sqrt(p(1−p)/n) with n = 10,000.

## Q1 – MLP vs CNN, and memorisation

**(a) Why an MLP may do badly.** An MLP flattens the image, so it has no idea that neighbouring pixels belong together, and a pattern it learned at one position does not carry over to another position. To test this reason on its own, I trained an MLP (3072-256-256-10, 855,050 params) and a small CNN (3 conv layers + FC, 896,522 params). They have almost the same number of parameters and the same data, optimiser and number of epochs (15). After training, I shifted the validation images by 0–6 pixels.

| Shift (px) | 0 | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| MLP val acc | 0.494 | 0.425 | 0.306 | 0.244 | 0.210 | 0.154 |
| CNN val acc | 0.741 | 0.675 | 0.504 | 0.462 | 0.398 | 0.276 |

![Q1(a): train (solid) and validation (dashed) accuracy of the MLP and the CNN.](Q1/figs/q1a_curves.png)

![Q1(a): validation accuracy when the images are shifted right and down by s pixels.](Q1/figs/q1a_shift.png)

Training curves are in Figure 1 and the shift results in Figure 2. Test accuracy: MLP 0.4957 ± 0.0098, CNN 0.7417 ± 0.0086.

*Interpretation:* With the same budget, the CNN is much better on clean images (0.741 vs 0.494 val). The MLP also fits the training set more slowly: it reaches 0.56 train accuracy after 15 epochs, while the CNN passes 0.95. So the MLP does worse even on data it has seen, which points to a poor inductive bias rather than plain overfitting. The shift test only partly supports the translation argument. A 2-pixel shift cuts the MLP to 62% of its clean accuracy (0.494 → 0.306) and the CNN to 68% (0.741 → 0.504). So the CNN keeps a little more, but it is far from shift-invariant either. That makes sense: it ends in a fully connected layer and saw no shifted images during training. My conclusion is that the main reason for the MLP's poor result is that it cannot share what it learns about local patterns across positions. Full shift invariance is a smaller part of the story, because neither model has it here. The curves also show the CNN starting to overfit after about epoch 10: validation peaks at 0.764, then slips to 0.741 while train accuracy reaches 0.97. The MLP's train and validation curves stay close together, so it underfits instead.

**(b) Memorisation.** I took 5,000 training images and gave 40% of them a wrong label. A bigger MLP (hidden size 1024, 4,206,602 params) was trained on them for 150 epochs. During training I tracked three things: accuracy on the clean part, how often the network outputs the *wrong* label on the noisy part (this is memorisation), and validation accuracy (Figure 3).

![Q1(b): training trajectory with 40% wrong labels. Validation peaks at epoch 18; the fit to the wrong labels rises later.](Q1/figs/q1b_memorisation.png)

| Epoch | Clean | Noisy: wrong label | Noisy: true label | Val |
|---|---|---|---|---|
| 10 | 0.371 | 0.096 | 0.307 | 0.316 |
| 18 (best) | – | – | – | **0.347** |
| 40 | 0.541 | 0.199 | 0.294 | 0.343 |
| 70 | 0.771 | 0.560 | 0.141 | 0.284 |
| 100 | 0.925 | 0.846 | 0.051 | 0.261 |
| 150 | 0.990 | 0.982 | 0.008 | 0.257 |

*What happened:* The run has two clear phases. Over roughly the first 40 epochs the network learns things that generalise. Validation peaks at 0.347 at epoch 18, and on the wrongly labelled images the network mostly ignores the wrong label: about 30% of them get their *true* class, and fewer than 20% get the wrong label. After about epoch 40 this flips. The fit to the wrong labels climbs from 0.20 to 0.98, the true-class rate on those images falls to almost 0, and validation drops to 0.257. That is the network memorising examples that carry no general pattern. Train accuracy alone would look excellent at the end (0.99 clean, 0.98 noisy). Only the trajectory, especially the noisy-part curves next to validation, shows that the late progress is memorisation, and that the model from around epoch 18 is better than the final one.

## Q2 – Why the CNN beats the MLP

**(a) Fairness criterion** (fixed before looking at the results): about the same parameter count, the same data split, no augmentation, the same optimiser, learning rate, batch size, epochs and seed. Both models were selected on validation.

| Model | Params | Clean test acc | Pixel-shuffled test acc |
|---|---|---|---|
| MLP | 855,050 | 0.4957 ± 0.0098 | 0.5027 ± 0.0098 |
| CNN | 896,522 | 0.7417 ± 0.0086 | 0.4929 ± 0.0098 |

With the same budget, the CNN beats the MLP on the clean test set by 24.6 points (0.742 vs 0.496), and the 95% intervals (about ±0.01) do not overlap. *Hypothesis:* the CNN wins because its small shared filters use local spatial structure (edges, small parts) that the MLP has to learn separately for every position.

**(b) Pixel shuffle.** I applied one fixed random permutation of the 1024 pixel positions to the train, validation and test images, then retrained both models. *Expected:* the MLP stays about the same, because pixel order means nothing to it, and the CNN drops sharply. *Observed:* this is exactly what happened. The MLP scored 0.503 (vs 0.496 clean, within the error bar), while the CNN fell from 0.742 to 0.493, down to the MLP's level. On shuffled pixels the CNN also overfits quickly (train 0.86, val about 0.48–0.51), because its small filters now see neighbours that are unrelated pixels (Figure 4). The pixel values and the labels are unchanged, so the only thing removed is spatial neighbourhood. The CNN's whole 24.6-point advantage disappears with it, which supports the explanation from (a): the CNN wins because it uses local spatial structure.

![Q2(b): train and validation accuracy of both models on pixel-shuffled images.](Q2/figs/q2b_curves.png)

**(c) Local texture vs. global layout.** I cut each test image into 16 patches of 8×8 and shuffled them, so local detail stays but the object layout is broken. The clean-trained CNN was tested on these images.

| Condition | Test acc | Conf. (correct) | Conf. (wrong) |
|---|---|---|---|
| Clean | 0.742 ± 0.009 | 0.944 | 0.796 |
| Pixel shuffled | 0.493 ± 0.010 | 0.813 | 0.664 |
| Patch shuffled | 0.206 ± 0.008 | 0.818 | 0.797 |

![Q2(c): test images (top) and the same images with their 8×8 patches shuffled (bottom).](Q2/figs/q2c_examples.png)

*Analysis:* With patches shuffled, accuracy falls from 0.742 to 0.206. That is still twice chance (0.10), so some class information sits in local texture and colour, but most of it is gone. So explanation (2) fits better: the CNN relies mostly on how the parts are arranged, not just on which local patterns are present. The errors are not random. About 21% of all patch-shuffled images are predicted as *deer*, and many others as horse, dog and bird. These classes often have green or brown natural backgrounds, so when the shape is broken the network falls back on colour and texture. The classes that keep the most accuracy are frog (217/1000), deer (381/1000) and airplane (314/1000), which have distinctive textures or backgrounds (green/brown, blue sky). Confidence on wrong answers stays high (0.797, the same as for clean errors), so the network does not notice that the input is broken; it is confidently wrong.

*Linking the three experiments:* (a) the CNN beats an MLP of the same size by about 25 points; (b) removing spatial neighbourhoods removes that whole advantage; (c) keeping neighbourhoods but breaking the global layout costs even more. The CNN's advantage comes from local spatial structure, and it uses it by putting local features together into a global layout.

## Q3 – Autoencoders

**(a) Bottleneck size.** The three autoencoders share the same encoder and decoder. Only the number of bottleneck channels changes.

| Bottleneck | Size | Params | Val MSE |
|---|---|---|---|
| 8×8×2 | 128 | 41,093 | 0.00574 |
| 8×8×8 | 512 | 48,011 | 0.00226 |
| 8×8×32 | 2048 | 75,683 | 0.00156 |

Based on reconstruction error alone I picked the 8×8×32 (2048) model, because it has the lowest validation MSE (0.00156, less than half of the 512 model and almost 4× lower than the 128 model). Its test MSE is 0.00157, almost the same as validation, so it has not overfit. The validation curves were still going down at epoch 15 for all three models, with small bumps (e.g. epoch 14), so longer training would lower all errors a bit but would not change the order. One caveat: 2048 numbers is two-thirds of the 3072 input values, so this bottleneck barely compresses. Lowest error here partly means "closest to copying the input". Q3(c) checks whether that also means more useful features.

**(b) Denoising.** Corruption: Gaussian noise (std 0.1, clipped). A classifier can still recognise these images, so a clean reconstruction is a realistic target. The denoising AE uses the same architecture, takes noisy images as input and clean images as the target, with fresh noise each batch and no labels. The classifier is the clean-trained CNN from Q2.

| Input to CNN | Test acc | MSE to clean |
|---|---|---|
| Clean | 0.742 ± 0.009 | 0 |
| Noisy | 0.521 ± 0.010 | 0.00930 |
| Clean AE(noisy) | 0.654 ± 0.009 | 0.00343 |
| Denoising AE(noisy) | 0.636 ± 0.009 | 0.00270 |

*Does denoising recover the information the classifier needs?* Only partly. Noise costs the CNN 22 points (0.742 → 0.521). Passing the noisy images through either autoencoder first wins back about 12–13 of them, but neither gets close to the clean 0.742. The interesting part is the comparison between the two autoencoders. The denoising AE produces images closer to the clean originals (MSE 0.00270 vs 0.00343), yet the classifier does slightly *worse* on them (0.636 vs 0.654; the gap is about twice the ±0.009 interval, so it is probably real but small). My reading is that the denoising AE learns to smooth the image. That removes the noise and lowers the pixel error, but it also blurs fine edges and texture that the CNN uses. So a better reconstruction in pixel terms does not mean the class information is back. Pixel MSE and "what the classifier needs" are different targets. (The val MSE printed during denoising training, 0.0019, is measured on clean inputs.)

**(c) Class information.** I froze each encoder and trained only a linear layer on top (linear probe).

| Model | Test MSE | Probe test acc |
|---|---|---|
| AE 128 | 0.00577 | 0.360 ± 0.009 |
| AE 512 | 0.00227 | 0.401 ± 0.010 |
| AE 2048 | 0.00157 | 0.402 ± 0.010 |
| Denoising AE (2048) | 0.00191 | 0.432 ± 0.010 |

*Do the two agree?* Only at the low end. Going from 128 to 512 lowers the error a lot and the probe goes up 4 points (0.360 → 0.401). Above that the two separate. The 2048 model reconstructs about 30% better than the 512 one but has the same probe accuracy (0.402 vs 0.401, well inside the error bar). The extra capacity is spent copying pixel detail, not on class information. The denoising AE shows the mismatch most clearly: its reconstruction of clean images is *worse* than the plain 2048 AE's (0.00191 vs 0.00157), yet it has the *best* probe accuracy (0.432, 3 points higher, outside the error bars). Having to remove noise stops it from simply copying the input and pushes it towards more general features. So reconstruction error is not a good measure of how much class information a representation holds. For scale, all the probes are below the MLP trained with labels on raw pixels (0.496) and far below the CNN (0.742). The unsupervised features keep some class information, but not much, and the linear probes stopped improving after a few epochs.

## Q4 (Bonus) – SVMs and clustering

**Representation:** PCA to 50 dimensions on raw pixels (fitted without labels), then standardised. The same features are used everywhere in Q4. SVMs are trained on a fixed stratified subset of 5,000 training images, chosen before model selection and used for every SVM. A kernel SVM on all 45k images was too slow. Each SVM fit is capped at 20,000 solver iterations. Validation = the 5k split; test = the official test set, used once.

**(a) C and kernel sweep** (Table 8 and Figure 6):

| Kernel | C | Train acc | Val acc | Frac. SV | Hit iteration cap |
|---|---|---|---|---|---|
| linear | 0.01 | 0.396 | 0.369 | 0.963 | no |
| linear | 0.1 | 0.406 | 0.367 | 0.934 | yes |
| linear | 1 | 0.409 | 0.367 | 0.929 | yes |
| linear | 10 | 0.258 | 0.253 | 0.986 | yes |
| linear | 100 | 0.195 | 0.191 | 0.982 | yes |
| rbf | 0.01 | 0.364 | 0.304 | 1.000 | no |
| rbf | 0.1 | 0.432 | 0.343 | 0.999 | no |
| **rbf** | **1** | **0.777** | **0.439** | **0.978** | no |
| rbf | 10 | 0.989 | 0.435 | 0.980 | no |
| rbf | 100 | 1.000 | 0.423 | 0.979 | no |
| poly | 0.01 | 0.176 | 0.105 | 1.000 | no |
| poly | 0.1 | 0.327 | 0.141 | 1.000 | no |
| poly | 1 | 0.783 | 0.313 | 0.989 | no |
| poly | 10 | 0.964 | 0.343 | 0.967 | no |
| poly | 100 | 0.998 | 0.346 | 0.957 | no |

Selected on validation: **RBF, C = 1**. Test accuracy: **0.435 ± 0.010**.

![Q4(a): train and validation accuracy (top) and fraction of support vectors (bottom) against C for each kernel (poly = degree 3).](Q4/figs/q4a_svm_sweep.png)

*What the sweep shows:*
- **RBF, small C (0.01–0.1):** underfits. Train and validation are both low, and almost every training point is a support vector.
- **RBF, C = 1:** best validation accuracy (0.439).
- **RBF, C = 10 and 100:** overfit. Train accuracy goes to 0.99 and then 1.00, while validation slowly drops to 0.423.
- **Poly:** overfits much harder. At C = 100 it fits the training set almost perfectly (0.998), but validation is only 0.346, so it generalises much worse than RBF. At small C it does worse than chance on validation (0.105), so the poly kernel needs a large C to do anything useful.
- **Linear:** stays around 0.37 validation, so a linear boundary on PCA pixel features underfits. For C ≥ 0.1 the solver hit the iteration cap. The drop at C = 10 and 100 (0.25 and 0.19) is most likely caused by this unfinished optimisation, not by the model itself, so I don't read it as overfitting.
- **Support vectors:** the fraction stays very high (above 0.93) for every setting. Even the best model uses about 98% of the training points as support vectors. In this feature space the classes overlap heavily, and almost every point is inside or on the margin.

**(b) Hard pairs.** Using the selected SVM's test confusion matrix, the three most confused pairs are listed in Table 9. "Confusions" counts errors in both directions, and "SV fraction" is the share of training points that are support vectors in a binary SVM trained on just that pair:

| Pair | Confusions | Pair error | SV fraction |
|---|---|---|---|
| automobile – truck | 382 | 0.191 | 0.84 |
| cat – dog | 380 | 0.190 | 0.95 |
| bird – deer | 357 | 0.178 | 0.92 |

Figure 7 shows the test images nearest each pairwise boundary, and Figure 8 shows support vectors of each binary SVM.

![Q4(b): test images nearest the boundary of a binary SVM trained on each hard pair (d = distance to the boundary).](Q4/figs/q4b_near_1_9.png|Q4/figs/q4b_near_3_5.png|Q4/figs/q4b_near_2_4.png)

![Q4(b): the first six support vectors of each binary SVM. The solver lists support vectors by class, so these all come from the first class of the pair.](Q4/figs/q4b_sv_1_9.png|Q4/figs/q4b_sv_3_5.png|Q4/figs/q4b_sv_2_4.png)

- **Automobile vs truck:** many are red or dark cars and a red truck, all shown front-on and filling the frame. The near-boundary images are almost all cars.
- **Cat vs dog:** grey, brown and cream fluffy animals in close-up. Backgrounds vary (dark, indoor, grass), so colour and fur texture are all the features have to go on. Five of the six nearest images are cats.
- **Bird vs deer:** brown and green natural scenes (grass, branches). Five of the six nearest images are deer, and one is a brown bird on a branch.

PCA on raw pixels keeps mainly overall colour, brightness and coarse layout, and these pairs are similar in exactly those things. The images near the boundary sit in a region where both classes mix. This is why cat vs dog needs 95% of its training points as support vectors. The vehicle pair needs fewer (84%), so its boundary is a bit cleaner, but there are simply many confusable images, so it still makes the most errors. These three pairs alone account for 1,119 of the 5,650 test errors (about 20%).

**(c) Clustering.** k-means with k = 10 (3 restarts) on the same PCA features of all 50,000 train and validation images, without labels. Test images are assigned to the nearest centre, and labels are used only for evaluation afterwards.

| Measure | Value |
|---|---|
| ARI vs true test labels | 0.057 |
| NMI vs true test labels | 0.107 |
| Accuracy (clusters mapped to majority class) | 0.246 |
| ARI (clusters vs. SVM predictions) | 0.100 |
| Agreement (mapped clusters vs. SVM) | 0.302 |

The numbers above are from the first run (`Q4/q4_log.txt`). k-means is multi-threaded and was not exactly repeatable: a second run with the same seed (`Q4/q4_log_run2.txt`) gave ARI 0.054, NMI 0.105 and mapped accuracy 0.233, with different cluster contents. So differences in the second or third decimal place are run-to-run noise. The conclusions below hold for both runs. The SVM results were identical in both runs.

The SVM gets 0.435 test accuracy; clustering gets 0.246 after the best mapping. The contingency table (in `Q4/q4_log.txt`) shows the clusters follow colour and scene type, not object class:
- Cluster 1 is mostly airplanes (413) but also takes 162 ships and 118 birds, which are images with sky or water backgrounds.
- Cluster 7 is mostly ship (328) and truck (230), cluster 0 is mostly automobile (196) and truck (174), and two clusters (7 and 8) both map to "ship".
- The animal classes spread over clusters 2, 3, 5 and 6 with no clear owner. For example, cluster 5 holds 315 frogs, 268 dogs, 243 cats and 185 deer.
- No cluster maps to bird.

*A class pair where the two methods fail in a similar way:* **cat and dog.** The SVM confuses them 380 times, and k-means puts both into the same clusters (2, 3 and 5 hold 222+206+243 cats and 183+253+268 dogs). **Automobile and truck** behave the same way: they are the SVM's worst pair and share clusters 0 and 7. When both methods, one with labels and one without, mix the same pair, the limit is the representation (PCA on pixels), not the classifier. The low ARI between clusters and SVM predictions (0.100) shows that apart from these shared failures, the two methods group images quite differently: the labels let the SVM find directions in the features that k-means cannot discover on its own.

## Use of tools / reused code

I used standard library implementations only: PyTorch, torchvision, scikit-learn, NumPy, pandas and Matplotlib. No pretrained models or external data were used. The experiments were run on Kaggle (Q1–Q3) and on my laptop (Q4), and every number in this report comes from those runs.
