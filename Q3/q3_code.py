# Q3 code (cells from assignment3.ipynb). Needs common_setup.py and Q1 (uses the trained cnn as the fixed classifier).

# ## Q3 (a) - Three convolutional autoencoders
# Same architecture, only the number of bottleneck channels changes: 8x8x2 = 128, 8x8x8 = 512 and 8x8x32 = 2048 numbers.

class AE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
                                     nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
                                     nn.Conv2d(64, c, 3, padding=1))
        self.decoder = nn.Sequential(nn.Conv2d(c, 64, 3, padding=1), nn.ReLU(), nn.Upsample(scale_factor=2),
                                     nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(), nn.Upsample(scale_factor=2),
                                     nn.Conv2d(32, 3, 3, padding=1), nn.Sigmoid())
    def forward(self, x):
        return self.decoder(self.encoder(x))

def add_noise(X):
    return (X + 0.1 * torch.randn_like(X)).clamp(0, 1)

def recon_error(ae, X_in, X_target):
    ae.eval(); total = 0
    with torch.no_grad():
        for b in batches(len(X_in), 1000, False):
            total += F.mse_loss(ae(X_in[b]), X_target[b], reduction="sum").item()
    return total / X_in.numel()

def train_ae(ae, noisy=False, epochs=15):
    ae.to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    for ep in range(epochs):
        ae.train()
        for b in batches(len(X_train), 128, True):
            x = X_train[b]
            inp = add_noise(x) if noisy else x
            loss = F.mse_loss(ae(inp), x)
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"epoch {ep+1}: val mse {recon_error(ae, X_val, X_val):.5f}")
    return ae

aes, ae_rows = {}, []
for c in [2, 8, 32]:
    torch.manual_seed(seed)
    aes[c] = train_ae(AE(c))
    ae_rows.append({"bottleneck": f"8x8x{c} = {64*c}", "params": count_params(aes[c]),
                    "val mse": recon_error(aes[c], X_val, X_val)})
print(pd.DataFrame(ae_rows))

best_c = min(aes, key=lambda c: recon_error(aes[c], X_val, X_val))
print("selected bottleneck channels:", best_c)
print("test mse of selected AE:", recon_error(aes[best_c], X_test, X_test))

# ## Q3 (b) - Denoising autoencoder
# Corruption: Gaussian noise with std 0.1, clipped to [0, 1]. The denoising AE has the same architecture as the selected
# AE and is trained with noisy images as input and clean images as target (new noise each batch, no labels).
# Fixed classifier: the clean-trained CNN from Q2(a).

torch.manual_seed(seed)
dae = train_ae(AE(best_c), noisy=True)

torch.manual_seed(seed + 1)          # one fixed noisy copy of the test set
X_test_noisy = add_noise(X_test)

def reconstruct(ae, X):
    ae.eval()
    with torch.no_grad():
        return torch.cat([ae(X[b]) for b in batches(len(X), 1000, False)])

rows = []
for name, X in [("clean test images", X_test),
                ("noisy test images", X_test_noisy),
                ("clean AE on noisy", reconstruct(aes[best_c], X_test_noisy)),
                ("denoising AE on noisy", reconstruct(dae, X_test_noisy))]:
    acc = accuracy(cnn, X, y_test)
    rows.append({"input to CNN": name, "test acc": acc, "95% CI": conf_interval(acc, 10000),
                 "mse to clean": F.mse_loss(X, X_test).item()})
pd.DataFrame(rows)

# ## Q3 (c) - How much class information is in each representation?
# Linear probe: freeze the encoder, flatten the bottleneck and train only a linear layer with labels.
# Then compare probe accuracy with reconstruction error.

def encode(ae, X):
    ae.eval()
    with torch.no_grad():
        return torch.cat([ae.encoder(X[b]).flatten(1) for b in batches(len(X), 1000, False)])

def linear_probe(ae):
    Ftr, Fva, Fte = encode(ae, X_train), encode(ae, X_val), encode(ae, X_test)
    mean, std = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr, Fva, Fte = (Ftr - mean) / std, (Fva - mean) / std, (Fte - mean) / std
    torch.manual_seed(seed)
    probe = nn.Linear(Ftr.shape[1], 10)
    train_classifier(probe, Ftr, y_train, Fva, y_val, epochs=10)
    return accuracy(probe, Fva, y_val), accuracy(probe, Fte, y_test)

probe_rows = []
for name, ae in [("AE 128", aes[2]), ("AE 512", aes[8]), ("AE 2048", aes[32]), (f"denoising AE {64*best_c}", dae)]:
    va, te = linear_probe(ae)
    probe_rows.append({"model": name, "test mse": recon_error(ae, X_test, X_test),
                       "probe val acc": va, "probe test acc": te, "95% CI": conf_interval(te, 10000)})
pd.DataFrame(probe_rows)
