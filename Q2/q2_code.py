# Q2 code (cells from assignment3.ipynb). Needs common_setup.py and Q1 (uses the trained mlp and cnn).

# ## Q2 (a) - CNN vs MLP
# Fairness criterion (fixed before looking at test results): about the same number of parameters (~0.86M vs ~0.90M),
# same 45k training images, no augmentation, Adam lr 1e-3, batch 128, 15 epochs, same seed. We reuse the two models from Q1(a).

results = []
for name, m in [("MLP", mlp), ("CNN", cnn)]:
    acc = accuracy(m, X_test, y_test)
    results.append({"model": name, "params": count_params(m), "condition": "clean",
                    "test acc": acc, "95% CI": conf_interval(acc, 10000)})
pd.DataFrame(results)

# ## Q2 (b) - Fixed pixel shuffle
# One random permutation of the 1024 pixel positions is applied to every train, val and test image (same for all three colour channels).
# Pixel values stay the same, only the spatial neighbourhood is destroyed. Expectation: the MLP is unchanged
# (it does not care about pixel order), the CNN drops a lot. If that happens, the CNN's advantage in (a) came from using local spatial structure.

g = torch.Generator().manual_seed(seed)
perm = torch.randperm(1024, generator=g).to(device)

def permute_pixels(X):
    return X.flatten(2)[:, :, perm].view(-1, 3, 32, 32)

Xp_train, Xp_val, Xp_test = permute_pixels(X_train), permute_pixels(X_val), permute_pixels(X_test)

torch.manual_seed(seed)
mlp_perm = MLP()
mlp_perm_hist = train_classifier(mlp_perm, Xp_train, y_train, Xp_val, y_val)
torch.manual_seed(seed)
cnn_perm = CNN()
cnn_perm_hist = train_classifier(cnn_perm, Xp_train, y_train, Xp_val, y_val)
plot_curves([mlp_perm_hist, cnn_perm_hist], ["MLP", "CNN"], "Q2(b) pixel-shuffled images", "Q2/figs/q2b_curves.png")

for name, m in [("MLP", mlp_perm), ("CNN", cnn_perm)]:
    acc = accuracy(m, Xp_test, y_test)
    results.append({"model": name, "params": count_params(m), "condition": "pixel shuffled",
                    "test acc": acc, "95% CI": conf_interval(acc, 10000)})
pd.DataFrame(results)

# ## Q2 (c) - Local texture or global layout?
# Two explanations for the CNN: (1) it mostly uses local patterns/texture, (2) it uses the global layout of the object.
# Test: cut every test image into a 4x4 grid of 8x8 patches and shuffle the patches (one fixed shuffle).
# Local patterns survive, the global layout does not. If (1) is true, accuracy stays well above chance;
# if (2) is true, it falls close to chance. We look at accuracy, confidence and which classes the errors go to.
# The clean-trained CNN is used (no retraining, this is a test-time probe).

patch_order = torch.randperm(16, generator=g)

def shuffle_patches(X):
    p = X.unfold(2, 8, 8).unfold(3, 8, 8)            # N,3,4,4,8,8
    p = p.reshape(-1, 3, 16, 8, 8)[:, :, patch_order]
    p = p.reshape(-1, 3, 4, 4, 8, 8).permute(0, 1, 2, 4, 3, 5)
    return p.reshape(-1, 3, 32, 32)

Xs_test = shuffle_patches(X_test)
plt.figure(figsize=(6, 2))
for i in range(4):
    plt.subplot(2, 4, i + 1); plt.imshow(X_test[i].permute(1, 2, 0).cpu()); plt.axis("off")
    plt.subplot(2, 4, i + 5); plt.imshow(Xs_test[i].permute(1, 2, 0).cpu()); plt.axis("off")
plt.savefig("Q2/figs/q2c_examples.png", bbox_inches="tight"); plt.show()

rows = []
for cond, X in [("clean", X_test), ("pixel shuffled (retrained model)", None), ("patch shuffled", Xs_test)]:
    if X is None:
        probs = get_probs(cnn_perm, Xp_test)
    else:
        probs = get_probs(cnn, X)
    pred = probs.argmax(1)
    correct = pred == y_test
    acc = correct.float().mean().item()
    conf = probs.max(1).values
    rows.append({"condition": cond, "test acc": acc, "95% CI": conf_interval(acc, 10000),
                 "mean conf (correct)": conf[correct].mean().item(),
                 "mean conf (wrong)": conf[~correct].mean().item()})
print(pd.DataFrame(rows))

# where do the errors go under patch shuffling?
pred = get_probs(cnn, Xs_test).argmax(1).cpu().numpy()
print(pd.crosstab(pd.Series([classes[i] for i in y_test.cpu().numpy()], name="true"),
                  pd.Series([classes[i] for i in pred], name="predicted")))
