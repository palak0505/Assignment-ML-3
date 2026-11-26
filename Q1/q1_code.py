# Q1 code (cells from assignment3.ipynb). Run common_setup.py first.

# ## Q1 (a) - MLP has no built-in translation invariance
# Both models get almost the same number of parameters, the same data, optimiser, learning rate, batch size and epochs.
# After training on clean images we shift the validation images by a few pixels. If the reason is missing translation
# invariance, the MLP should lose much more accuracy than the CNN when images move.

torch.manual_seed(seed)
mlp = MLP()
mlp_hist = train_classifier(mlp, X_train, y_train, X_val, y_val)
torch.manual_seed(seed)
cnn = CNN()
cnn_hist = train_classifier(cnn, X_train, y_train, X_val, y_val)
plot_curves([mlp_hist, cnn_hist], ["MLP", "CNN"], "Q1(a) MLP vs CNN", "Q1/figs/q1a_curves.png")

def shift_images(X, s):
    # move the image s pixels right and down, fill the gap with zeros
    out = torch.roll(X, shifts=(s, s), dims=(2, 3))
    if s > 0:
        out[:, :, :s, :] = 0
        out[:, :, :, :s] = 0
    return out

shifts = [0, 1, 2, 3, 4, 6]
mlp_shift = [accuracy(mlp, shift_images(X_val, s), y_val) for s in shifts]
cnn_shift = [accuracy(cnn, shift_images(X_val, s), y_val) for s in shifts]
print(pd.DataFrame({"shift": shifts, "MLP val acc": mlp_shift, "CNN val acc": cnn_shift}))

plt.figure(figsize=(5, 3.5))
plt.plot(shifts, mlp_shift, "o-", label="MLP")
plt.plot(shifts, cnn_shift, "o-", label="CNN")
plt.xlabel("shift (pixels)"); plt.ylabel("val accuracy"); plt.title("Q1(a) accuracy under shift"); plt.legend()
plt.savefig("Q1/figs/q1a_shift.png", bbox_inches="tight"); plt.show()

# ## Q1 (b) - Memorisation with noisy labels
# We take 5,000 training images and give 40% of them a wrong random label. A larger MLP is trained for many epochs.
# We track accuracy on the clean-label part, on the wrong-label part (fitting the wrong label = memorising) and on validation.

rng = np.random.RandomState(seed)
sub = rng.choice(len(X_train), 5000, replace=False)
X_small = X_train[sub]
y_true_small = y_train[sub]
y_noisy = y_true_small.clone()
is_noisy = torch.tensor(rng.rand(5000) < 0.4, device=device)
offset = torch.tensor(rng.randint(1, 10, 5000), device=device)   # never the true class
y_noisy[is_noisy] = (y_true_small[is_noisy] + offset[is_noisy]) % 10

torch.manual_seed(seed)
big_mlp = MLP(hidden=1024).to(device)
print("memorisation MLP params:", count_params(big_mlp))
opt = torch.optim.Adam(big_mlp.parameters(), lr=1e-3)
mem = {"clean part": [], "noisy part (fits wrong label)": [], "noisy part (predicts true label)": [], "val": []}
for ep in range(150):
    big_mlp.train()
    for b in batches(5000, 128, True):
        loss = F.cross_entropy(big_mlp(X_small[b]), y_noisy[b])
        opt.zero_grad(); loss.backward(); opt.step()
    pred = get_probs(big_mlp, X_small).argmax(1)
    mem["clean part"].append((pred[~is_noisy] == y_noisy[~is_noisy]).float().mean().item())
    mem["noisy part (fits wrong label)"].append((pred[is_noisy] == y_noisy[is_noisy]).float().mean().item())
    mem["noisy part (predicts true label)"].append((pred[is_noisy] == y_true_small[is_noisy]).float().mean().item())
    mem["val"].append(accuracy(big_mlp, X_val, y_val))
    if (ep + 1) % 10 == 0:
        print(ep + 1, {k: round(v[-1], 3) for k, v in mem.items()})

plt.figure(figsize=(6, 4))
for k, v in mem.items():
    plt.plot(v, label=k)
plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.title("Q1(b) memorisation of noisy labels"); plt.legend()
plt.savefig("Q1/figs/q1b_memorisation.png", bbox_inches="tight"); plt.show()
best_ep = int(np.argmax(mem["val"]))
print("best val epoch:", best_ep + 1, "val acc:", mem["val"][best_ep], "final val acc:", mem["val"][-1])

# Q1 test accuracy of the selected models (models picked on validation)
for name, m in [("MLP", mlp), ("CNN", cnn)]:
    acc = accuracy(m, X_test, y_test)
    print(f"{name}: params {count_params(m)}, test acc {acc:.4f} +- {conf_interval(acc, 10000):.4f}")
