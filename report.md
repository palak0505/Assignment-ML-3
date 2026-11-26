# ML Assignment 3 – MLPs, CNNs, Autoencoders, SVMs and Clustering on CIFAR-10

**Name:** Palak Jat  **Roll number:** M26MAC006  **GitHub:** https://github.com/palak0505/Assignment-ML-3

**Abstract.** In this assignment I compare an MLP and a CNN of the same size on CIFAR-10 and then try to find out why the CNN is better by removing spatial structure in two ways. I also look at memorisation with noisy labels, train convolutional and denoising autoencoders, and check how much class information their codes keep. For the bonus part I compare SVMs and k-means on PCA features. Q1–Q3 were run with `assignment3.ipynb` on Kaggle (T4 GPU) and Q4 on CPU with `Q4/q4.py` (same split and settings). The code, figures and results for each question are in the GitHub repository.

## Setup

I used the 50,000 CIFAR-10 training images and split them (stratified) into 45,000 for training and 5,000 for validation. The seed is the digits of my roll number (M26MAC006 → 26006). All choices like model size, epochs, bottleneck, kernel and C were made on the validation set. The test set was only used at the end. I did not use data augmentation. All networks use Adam with lr 1e-3, batch size 128 and pixel values in [0, 1]. For test accuracies I give a 95% interval, ±1.96·sqrt(p(1−p)/n) with n = 10,000.

## Q1 – MLP vs CNN, and memorisation

**(a) Why an MLP may do badly.** An MLP flattens the image into one long vector. It does not know which pixels are next to each other, and a pattern learned in one place is not reused in another place. To test this, I trained an MLP (3072-256-256-10, 855,050 params) and a small CNN (3 conv layers + FC, 896,522 params). Both have almost the same number of parameters and use the same data, optimiser and 15 epochs. After training I shifted the validation images by 0 to 6 pixels and measured accuracy again.

| Shift (px) | 0 | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| MLP val acc | 0.494 | 0.425 | 0.306 | 0.244 | 0.210 | 0.154 |
| CNN val acc | 0.741 | 0.675 | 0.504 | 0.462 | 0.398 | 0.276 |

![Q1(a): train (solid) and validation (dashed) accuracy of the MLP and the CNN.](Q1/figs/q1a_curves.png)

![Q1(a): validation accuracy when the images are shifted right and down by s pixels.](Q1/figs/q1a_shift.png)

Figure 1 shows the training curves and Figure 2 the shift results. Test accuracy: MLP 0.4957 ± 0.0098, CNN 0.7417 ± 0.0086.

*Interpretation:* With the same number of parameters, the CNN is much better (0.741 vs 0.494 on validation). The MLP is also slow to fit the training data: after 15 epochs its train accuracy is only 0.56, while the CNN goes above 0.95. So the MLP is weak even on images it has already seen, which means the problem is the architecture and not overfitting. The shift test supports the translation idea only partly. After a 2-pixel shift the MLP keeps 62% of its accuracy (0.494 → 0.306) and the CNN keeps 68% (0.741 → 0.504). The CNN holds up a bit better, but it is not shift-invariant either, because it has a fully connected layer at the end and never saw shifted images in training. So I think the main reason the MLP does badly is that it cannot reuse local patterns at different positions. Full shift invariance matters less here, since neither model has it. From the curves, the CNN starts to overfit after about epoch 10: validation is highest at 0.764 and then goes down to 0.741 while train accuracy reaches 0.97. The MLP's train and validation curves stay close, so it underfits.

**(b) Memorisation.** I took 5,000 training images and changed the label of 40% of them to a wrong class. Then I trained a bigger MLP (hidden size 1024, 4,206,602 params) on them for 150 epochs. During training I recorded the accuracy on the clean part, how often the network gives the *wrong* label on the noisy part (this is memorisation), and the validation accuracy (Figure 3).

![Q1(b): training trajectory with 40% wrong labels. Validation peaks at epoch 18; the fit to the wrong labels rises later.](Q1/figs/q1b_memorisation.png)

| Epoch | Clean | Noisy: wrong label | Noisy: true label | Val |
|---|---|---|---|---|
| 10 | 0.371 | 0.096 | 0.307 | 0.316 |
| 18 (best) | – | – | – | **0.347** |
| 40 | 0.541 | 0.199 | 0.294 | 0.343 |
| 70 | 0.771 | 0.560 | 0.141 | 0.284 |
| 100 | 0.925 | 0.846 | 0.051 | 0.261 |
| 150 | 0.990 | 0.982 | 0.008 | 0.257 |

*What happened:* There are two phases. In roughly the first 40 epochs the network learns useful features. Validation is best at epoch 18 (0.347), and for the wrongly labelled images the network mostly does not follow the wrong label: about 30% of them are predicted as their *true* class and less than 20% as the wrong label. After epoch 40 this changes. The fit to the wrong labels goes from 0.20 to 0.98, the true-class rate on those images drops to almost 0, and validation falls to 0.257. Here the network is just memorising examples that have no general pattern. If I only looked at the final train accuracy (0.99 clean, 0.98 noisy), the model would look very good. The memorisation only shows up in the curves over time, especially the noisy-part curves next to the validation curve. They also show that the model around epoch 18 is better than the final one.

## Q2 – Why the CNN beats the MLP

**(a) Fairness criterion** (decided before looking at the results): about the same number of parameters, same data split, no augmentation, same optimiser, learning rate, batch size, epochs and seed. Both models were selected on validation.

| Model | Params | Clean test acc | Pixel-shuffled test acc |
|---|---|---|---|
| MLP | 855,050 | 0.4957 ± 0.0098 | 0.5027 ± 0.0098 |
| CNN | 896,522 | 0.7417 ± 0.0086 | 0.4929 ± 0.0098 |

On the clean test set the CNN is 24.6 points better than the MLP (0.742 vs 0.496), and the 95% intervals (about ±0.01) do not overlap. *Hypothesis:* the CNN wins because its small shared filters use local spatial structure (edges, small parts). The MLP has to learn these separately for every position.

**(b) Pixel shuffle.** I made one fixed random permutation of the 1024 pixel positions and applied it to the train, validation and test images. Then I retrained both models. *Expected:* the MLP should stay about the same, because pixel order does not matter to it, and the CNN should drop a lot. *Observed:* this is what happened. The MLP got 0.503 (0.496 on clean images, so within the error bar) and the CNN dropped from 0.742 to 0.493, the same level as the MLP. On shuffled images the CNN also overfits quickly (train 0.86, validation about 0.48–0.51), because its filters now look at neighbouring pixels that are unrelated (Figure 4). The pixel values and labels did not change, only the neighbourhood structure was removed, and the whole 24.6-point advantage of the CNN went away. This supports the hypothesis from (a).

![Q2(b): train and validation accuracy of both models on pixel-shuffled images.](Q2/figs/q2b_curves.png)

**(c) Local texture vs. global layout.** Here I split each test image into 16 patches of 8×8 and shuffled the patches. The local details stay the same but the layout of the object is broken. I tested the CNN trained on clean images on these.

| Condition | Test acc | Conf. (correct) | Conf. (wrong) |
|---|---|---|---|
| Clean | 0.742 ± 0.009 | 0.944 | 0.796 |
| Pixel shuffled | 0.493 ± 0.010 | 0.813 | 0.664 |
| Patch shuffled | 0.206 ± 0.008 | 0.818 | 0.797 |

![Q2(c): test images (top) and the same images with their 8×8 patches shuffled (bottom).](Q2/figs/q2c_examples.png)

*Analysis:* With shuffled patches the accuracy drops from 0.742 to 0.206. This is still twice the chance level (0.10), so some information is in the local texture and colour, but most of it is lost. So the second explanation fits better: the CNN depends mostly on how the parts are arranged, not only on which local patterns appear. The mistakes are not random. About 21% of all patch-shuffled images are predicted as *deer*, and many others as horse, dog or bird. These classes usually have green or brown backgrounds, so when the shape is gone the network uses colour and texture instead. The classes with the most correct answers are deer (381/1000), airplane (314/1000) and frog (217/1000), which have typical textures or backgrounds (green/brown, blue sky). The confidence on wrong answers is still high (0.797, the same as for errors on clean images), so the network does not "know" that the input is broken.

*Linking the three experiments:* (a) the CNN is about 25 points better than an MLP of the same size; (b) when spatial neighbourhoods are removed, this advantage disappears; (c) when neighbourhoods are kept but the global layout is broken, accuracy drops even more. So the CNN's advantage comes from local spatial structure, and it combines these local features into a global layout.

## Q3 – Autoencoders

**(a) Bottleneck size.** The three autoencoders have the same encoder and decoder. Only the number of channels in the bottleneck is different.

| Bottleneck | Size | Params | Val MSE |
|---|---|---|---|
| 8×8×2 | 128 | 41,093 | 0.00574 |
| 8×8×8 | 512 | 48,011 | 0.00226 |
| 8×8×32 | 2048 | 75,683 | 0.00156 |

If only reconstruction error counts, I choose the 8×8×32 (2048) model, since it has the lowest validation MSE (0.00156, less than half of the 512 model and almost 4 times lower than the 128 model). Its test MSE is 0.00157, about the same as validation, so it did not overfit. All three validation curves were still going down at epoch 15 (with small jumps, e.g. at epoch 14). Training longer would lower all the errors a little, but the order would stay the same. One problem: 2048 values is two-thirds of the 3072 input values, so this bottleneck hardly compresses the image. A low error here partly just means it is close to copying the input. Q3(c) checks if this also gives more useful features.

**(b) Denoising.** As corruption I used Gaussian noise (std 0.1, clipped to [0, 1]). The images are still recognisable with this noise, so getting back the clean image is a reasonable goal. The denoising AE has the same architecture, takes noisy images as input and the clean images as target, uses new noise in every batch and no labels. The classifier is the CNN trained on clean images from Q2.

| Input to CNN | Test acc | MSE to clean |
|---|---|---|
| Clean | 0.742 ± 0.009 | 0 |
| Noisy | 0.521 ± 0.010 | 0.00930 |
| Clean AE(noisy) | 0.654 ± 0.009 | 0.00343 |
| Denoising AE(noisy) | 0.636 ± 0.009 | 0.00270 |

*Does denoising recover the information the classifier needs?* Only partly. The noise costs the CNN 22 points (0.742 → 0.521). Putting the noisy images through either autoencoder first gives back about 12–13 points, but both stay well below 0.742. When I compare the two autoencoders, the denoising AE gives images that are closer to the clean ones (MSE 0.00270 vs 0.00343), but the classifier is a bit *worse* on them (0.636 vs 0.654). The gap is about twice the ±0.009 interval, so it is probably real, but small. I think the denoising AE learns to smooth the image. This removes noise and lowers the pixel error, but it also blurs edges and texture that the CNN needs. So a lower pixel error does not mean the class information is back. (The val MSE printed while training the denoising AE, 0.0019, is on clean inputs.)

**(c) Class information.** I froze each encoder and trained only a linear layer on top of it (linear probe).

| Model | Test MSE | Probe test acc |
|---|---|---|
| AE 128 | 0.00577 | 0.360 ± 0.009 |
| AE 512 | 0.00227 | 0.401 ± 0.010 |
| AE 2048 | 0.00157 | 0.402 ± 0.010 |
| Denoising AE (2048) | 0.00191 | 0.432 ± 0.010 |

*Do the two agree?* Only for the smaller bottlenecks. From 128 to 512 the error goes down a lot and the probe accuracy goes up by 4 points (0.360 → 0.401). After that they do not agree. The 2048 model reconstructs about 30% better than the 512 model, but its probe accuracy is the same (0.402 vs 0.401, inside the error bar). The extra capacity is used to copy pixel details, not to keep more class information. The denoising AE shows this most clearly: it reconstructs clean images *worse* than the normal 2048 AE (0.00191 vs 0.00157) but has the *best* probe accuracy (0.432, 3 points higher, outside the error bars). Because it has to remove noise, it cannot just copy the input, and it learns more general features. So reconstruction error is not a good way to measure how much class information is in a representation. For comparison, all probes are below the MLP trained with labels on raw pixels (0.496) and far below the CNN (0.742). The autoencoder features keep some class information but not a lot. The linear probes also stopped improving after a few epochs.

## Q4 (Bonus) – SVMs and clustering

**Representation:** PCA to 50 dimensions on the raw pixels (fitted without labels), then standardised. I used these features for everything in Q4. The SVMs are trained on a fixed stratified subset of 5,000 training images, chosen before model selection and used for every SVM, because a kernel SVM on all 45k images was too slow. Each SVM fit is limited to 20,000 solver iterations. Validation is the 5k split and test is the official test set, used once.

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
- **RBF, small C (0.01–0.1):** underfitting. Train and validation accuracy are both low, and almost all training points are support vectors.
- **RBF, C = 1:** best validation accuracy (0.439).
- **RBF, C = 10 and 100:** overfitting. Train accuracy goes up to 0.99 and 1.00, but validation slowly drops to 0.423.
- **Poly:** overfits much more. At C = 100 it fits the training set almost perfectly (0.998) but gets only 0.346 on validation, which is much worse than RBF. With small C it is close to chance on validation (0.105), so it needs a large C to work at all.
- **Linear:** stays around 0.37 on validation, so a linear boundary on PCA pixel features underfits. For C ≥ 0.1 the solver reached the iteration limit. The drop at C = 10 and 100 (0.25 and 0.19) is most likely because the optimisation did not finish, not because of the model, so I do not count it as overfitting.
- **Support vectors:** the fraction is very high (above 0.93) for every setting. Even the best model uses about 98% of the training points as support vectors. This means the classes overlap a lot in this feature space and almost every point is inside or on the margin.

**(b) Hard pairs.** From the confusion matrix of the selected SVM on the test set, the three most confused pairs are in Table 9. "Confusions" counts errors in both directions. "SV fraction" is the share of training points that become support vectors in a binary SVM trained only on that pair.

| Pair | Confusions | Pair error | SV fraction |
|---|---|---|---|
| automobile – truck | 382 | 0.191 | 0.84 |
| cat – dog | 380 | 0.190 | 0.95 |
| bird – deer | 357 | 0.178 | 0.92 |

Figure 7 shows the test images closest to each pairwise boundary and Figure 8 shows support vectors of each binary SVM.

![Q4(b): test images nearest the boundary of a binary SVM trained on each hard pair (d = distance to the boundary).](Q4/figs/q4b_near_1_9.png|Q4/figs/q4b_near_3_5.png|Q4/figs/q4b_near_2_4.png)

![Q4(b): the first six support vectors of each binary SVM. The solver lists support vectors by class, so these all come from the first class of the pair.](Q4/figs/q4b_sv_1_9.png|Q4/figs/q4b_sv_3_5.png|Q4/figs/q4b_sv_2_4.png)

- **Automobile vs truck:** mostly red or dark cars and one red truck, seen from the front and filling the image. Almost all of the images near the boundary are cars.
- **Cat vs dog:** grey, brown and cream furry animals in close-up. The backgrounds are different (dark, indoor, grass), so the features only have colour and fur texture to go on. Five of the six closest images are cats.
- **Bird vs deer:** brown and green nature scenes (grass, branches). Five of the six closest images are deer and one is a brown bird on a branch.

PCA on raw pixels mostly keeps the overall colour, brightness and rough layout, and these pairs look alike in exactly these things. Images near the boundary are in a region where both classes are mixed. This is why the cat vs dog SVM needs 95% of its training points as support vectors. The vehicle pair needs fewer (84%), so its boundary is a little cleaner, but there are many similar-looking images, so it still has the most errors. These three pairs alone cause 1,119 of the 5,650 test errors (about 20%).

**(c) Clustering.** I ran k-means with k = 10 (3 restarts) on the same PCA features of all 50,000 train and validation images, without labels. Each test image is assigned to the nearest centre. Labels were used only afterwards, for evaluation.

| Measure | Value |
|---|---|
| ARI vs true test labels | 0.057 |
| NMI vs true test labels | 0.107 |
| Accuracy (clusters mapped to majority class) | 0.246 |
| ARI (clusters vs. SVM predictions) | 0.100 |
| Agreement (mapped clusters vs. SVM) | 0.302 |

These numbers are from the first run (`Q4/q4_log.txt`). k-means runs on several threads and the result was not exactly the same every time. A second run with the same seed (`Q4/q4_log_run2.txt`) gave ARI 0.054, NMI 0.105 and mapped accuracy 0.233, with different clusters. So differences in the second or third decimal are just noise between runs. The conclusions below are true for both runs, and the SVM results were exactly the same in both.

The SVM reaches 0.435 test accuracy and the clustering 0.246 after mapping. The contingency table (in `Q4/q4_log.txt`) shows that the clusters follow colour and type of scene, not the object class:
- Cluster 1 is mostly airplanes (413) but also has 162 ships and 118 birds, i.e. images with sky or water in the background.
- Cluster 7 is mostly ship (328) and truck (230), cluster 0 is mostly automobile (196) and truck (174), and two clusters (7 and 8) both map to "ship".
- The animal classes are spread over clusters 2, 3, 5 and 6 without a clear owner. For example, cluster 5 has 315 frogs, 268 dogs, 243 cats and 185 deer.
- No cluster maps to bird.

*A class pair where both methods fail in a similar way:* **cat and dog.** The SVM confuses them 380 times, and k-means puts both into the same clusters (clusters 2, 3 and 5 contain 222+206+243 cats and 183+253+268 dogs). **Automobile and truck** are similar: they are the SVM's worst pair and they share clusters 0 and 7. When both methods, one with labels and one without, mix up the same pair, the problem is the representation (PCA on pixels) and not the classifier. The ARI between clusters and SVM predictions is low (0.100), so apart from these shared mistakes the two methods group the images quite differently. With labels, the SVM can find directions in the features that k-means cannot find by itself.

## Use of tools / reused code

I only used standard library implementations: PyTorch, torchvision, scikit-learn, NumPy, pandas and Matplotlib. No pretrained models or external data were used. The experiments were run on Kaggle (Q1–Q3) and on my laptop (Q4), and all numbers in this report come from these runs.
