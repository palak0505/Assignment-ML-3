# Q4 code as in assignment3.ipynb. A standalone CPU version is in q4.py.

# ## Q4 (Bonus) - SVMs and clustering
# Fixed representation: PCA to 50 dimensions on raw pixels (fitted without labels), then standardised.
# SVMs are trained on a stratified 5,000-image subset of the 45k training split, chosen before model selection
# and used for every SVM run. Validation = the 5k split, test = official test set.

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

Xtr_np, ytr_np = X_train.flatten(1).cpu().numpy(), y_train.cpu().numpy()
Xva_np, yva_np = X_val.flatten(1).cpu().numpy(), y_val.cpu().numpy()
Xte_np, yte_np = X_test.flatten(1).cpu().numpy(), y_test.cpu().numpy()

svm_idx, _ = train_test_split(np.arange(len(ytr_np)), train_size=5000, stratify=ytr_np, random_state=seed)

pca = PCA(50, random_state=seed).fit(Xtr_np[svm_idx])
scaler = StandardScaler().fit(pca.transform(Xtr_np[svm_idx]))
def features(X):
    return scaler.transform(pca.transform(X))

F_sub, y_sub = features(Xtr_np[svm_idx]), ytr_np[svm_idx]
F_val, F_test = features(Xva_np), features(Xte_np)

svm_rows = []
for kernel in ["linear", "rbf", "poly"]:
    for C in [0.01, 0.1, 1, 10, 100]:
        svm = SVC(kernel=kernel, C=C, degree=3, gamma="scale", max_iter=20000, cache_size=2000).fit(F_sub, y_sub)
        row = {"kernel": kernel, "C": C, "train acc": svm.score(F_sub, y_sub),
               "val acc": svm.score(F_val, yva_np), "frac SV": svm.n_support_.sum() / len(y_sub)}
        svm_rows.append(row); print(row)
svm_table = pd.DataFrame(svm_rows)

fig, ax = plt.subplots(2, 1, figsize=(5, 6.5))
for kernel in ["linear", "rbf", "poly"]:
    t = svm_table[svm_table.kernel == kernel]
    ax[0].semilogx(t.C, t["train acc"], "o-", label=kernel + " train")
    ax[0].semilogx(t.C, t["val acc"], "o--", label=kernel + " val")
    ax[1].semilogx(t.C, t["frac SV"], "o-", label=kernel)
ax[0].set_xlabel("C"); ax[0].set_ylabel("accuracy"); ax[0].legend(fontsize=7)
ax[1].set_xlabel("C"); ax[1].set_ylabel("fraction of support vectors"); ax[1].legend()
plt.savefig("Q4/figs/q4a_svm_sweep.png", bbox_inches="tight"); plt.show()

best = svm_table.loc[svm_table["val acc"].idxmax()]
print("selected:", best.kernel, best.C)
best_svm = SVC(kernel=best.kernel, C=best.C, degree=3, gamma="scale", max_iter=20000, cache_size=2000).fit(F_sub, y_sub)
svm_test_pred = best_svm.predict(F_test)
svm_test_acc = (svm_test_pred == yte_np).mean()
print(f"SVM test acc: {svm_test_acc:.4f} +- {conf_interval(svm_test_acc, 10000):.4f}")
svm_table

# ## Q4 (b) - Hard class pairs
# The three most confused class pairs on the test set. For each pair we fit a binary SVM with the same kernel and C on the
# two classes, then show some of its support vectors and the test images closest to its decision boundary.

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(yte_np, svm_test_pred)
pair_scores = [((i, j), cm[i, j] + cm[j, i]) for i in range(10) for j in range(i + 1, 10)]
hard_pairs = sorted(pair_scores, key=lambda p: -p[1])[:3]

def show(img_rows, title, filename):
    plt.figure(figsize=(8, 2.2))
    for k, (img, text) in enumerate(img_rows):
        plt.subplot(1, len(img_rows), k + 1)
        plt.imshow(img.reshape(3, 32, 32).transpose(1, 2, 0)); plt.title(text, fontsize=7); plt.axis("off")
    plt.suptitle(title, fontsize=9); plt.savefig("Q4/figs/" + filename, bbox_inches="tight"); plt.show()

for (a, b), n_err in hard_pairs:
    in_pair = np.isin(y_sub, [a, b])
    pair_svm = SVC(kernel=best.kernel, C=best.C, degree=3, gamma="scale", max_iter=20000, cache_size=2000).fit(F_sub[in_pair], y_sub[in_pair])
    pair_imgs = Xtr_np[svm_idx][in_pair]
    pair_labels = y_sub[in_pair]
    sv = pair_svm.support_[:6]
    show([(pair_imgs[k], "SV: " + classes[pair_labels[k]]) for k in sv],
         f"{classes[a]} vs {classes[b]}: support vectors", f"q4b_sv_{a}_{b}.png")

    test_in = np.where(np.isin(yte_np, [a, b]))[0]
    dist = np.abs(pair_svm.decision_function(F_test[test_in]))
    near = test_in[np.argsort(dist)[:6]]
    show([(Xte_np[k], f"true {classes[yte_np[k]]}\nd={d:.2f}") for k, d in zip(near, np.sort(dist)[:6])],
         f"{classes[a]} vs {classes[b]}: test images nearest boundary", f"q4b_near_{a}_{b}.png")
    pair_err = n_err / (cm[a].sum() + cm[b].sum())
    print(f"{classes[a]} vs {classes[b]}: {n_err} confusions, pair error rate {pair_err:.3f}, "
          f"binary SVM support vector fraction {len(pair_svm.support_) / in_pair.sum():.2f}")

# ## Q4 (c) - Clustering
# K-means with k = 10 on the same PCA features of all 50k train + val images, without labels.
# Test images are assigned to the nearest centre. Labels are only used afterwards for evaluation.

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

F_all = np.vstack([features(Xtr_np), F_val])
kmeans = KMeans(n_clusters=10, n_init=3, random_state=seed).fit(F_all)
test_clusters = kmeans.predict(F_test)

print("ARI vs true labels:", adjusted_rand_score(yte_np, test_clusters))
print("NMI vs true labels:", normalized_mutual_info_score(yte_np, test_clusters))
print("ARI vs SVM predictions:", adjusted_rand_score(svm_test_pred, test_clusters))

table = pd.crosstab(pd.Series([classes[i] for i in yte_np], name="true class"),
                    pd.Series(test_clusters, name="cluster"))
print(table)

# map each cluster to its majority class (labels used only for evaluation)
all_labels = np.concatenate([ytr_np, yva_np])
cluster_to_class = {c: np.bincount(all_labels[kmeans.labels_ == c], minlength=10).argmax() for c in range(10)}
mapped = np.array([cluster_to_class[c] for c in test_clusters])
print("mapped cluster accuracy vs true labels:", (mapped == yte_np).mean())
print("agreement between mapped clusters and SVM:", (mapped == svm_test_pred).mean())
