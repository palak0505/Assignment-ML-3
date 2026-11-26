# Shared setup: imports, seed, CIFAR-10 split, helpers and the MLP/CNN models.
# Run this first (it is the first cells of assignment3.ipynb).

# # ML Assignment 3 - MLPs, CNNs, Autoencoders, SVMs and Clustering on CIFAR-10
# Run on Google Colab: **Runtime > Change runtime type > T4 GPU**, then **Runtime > Run all**.
# Figures are saved in Q1/figs ... Q4/figs.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.model_selection import train_test_split

ROLL_NO = "M26MAC006"
digits = "".join(ch for ch in ROLL_NO if ch.isdigit())
assert digits != "", "Please put your roll number in ROLL_NO"
seed = int(digits) % (2**32)   # numpy/sklearn need a seed below 2^32
print("seed =", seed)

torch.manual_seed(seed)
np.random.seed(seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device =", device)
for q in ["Q1", "Q2", "Q3", "Q4"]:
    os.makedirs(q + "/figs", exist_ok=True)

# Load CIFAR-10 and make the stratified 45k / 5k split
train_set = torchvision.datasets.CIFAR10("data", train=True, download=True)
test_set = torchvision.datasets.CIFAR10("data", train=False, download=True)
classes = test_set.classes

X_all = torch.tensor(train_set.data).permute(0, 3, 1, 2).float() / 255
y_all = torch.tensor(train_set.targets)
X_test = (torch.tensor(test_set.data).permute(0, 3, 1, 2).float() / 255).to(device)
y_test = torch.tensor(test_set.targets).to(device)

train_idx, val_idx = train_test_split(np.arange(50000), test_size=5000,
                                      stratify=y_all.numpy(), random_state=seed)
X_train, y_train = X_all[train_idx].to(device), y_all[train_idx].to(device)
X_val, y_val = X_all[val_idx].to(device), y_all[val_idx].to(device)
print(X_train.shape, X_val.shape, X_test.shape)

# Helper functions used by all questions
def batches(n, batch_size, shuffle):
    order = torch.randperm(n, device=device) if shuffle else torch.arange(n, device=device)
    for i in range(0, n, batch_size):
        yield order[i:i + batch_size]

def get_probs(model, X):
    model.eval()
    out = []
    with torch.no_grad():
        for b in batches(len(X), 1000, False):
            out.append(F.softmax(model(X[b]), dim=1))
    return torch.cat(out)

def accuracy(model, X, y):
    return (get_probs(model, X).argmax(1) == y).float().mean().item()

def conf_interval(acc, n):
    # 95% normal-approximation interval for an accuracy
    return 1.96 * np.sqrt(acc * (1 - acc) / n)

def count_params(model):
    return sum(p.numel() for p in model.parameters())

def train_classifier(model, X, y, Xv, yv, epochs=15, lr=1e-3, batch_size=128):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"train_acc": [], "val_acc": []}
    for ep in range(epochs):
        model.train()
        for b in batches(len(X), batch_size, True):
            loss = F.cross_entropy(model(X[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        hist["train_acc"].append(accuracy(model, X, y))
        hist["val_acc"].append(accuracy(model, Xv, yv))
        print(f"epoch {ep+1}: train acc {hist['train_acc'][-1]:.3f}  val acc {hist['val_acc'][-1]:.3f}")
    return hist

def plot_curves(hists, names, title, filename):
    plt.figure(figsize=(6, 4))
    for h, name in zip(hists, names):
        plt.plot(h["train_acc"], label=name + " train")
        plt.plot(h["val_acc"], "--", label=name + " val")
    plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.title(title); plt.legend()
    plt.savefig(filename, bbox_inches="tight"); plt.show()

# The two models used in Q1 and Q2 (similar parameter count)
class MLP(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(),
                                 nn.Linear(3072, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 10))
    def forward(self, x):
        return self.net(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Flatten(),
                                 nn.Linear(256 * 4 * 4, 128), nn.ReLU(),
                                 nn.Linear(128, 10))
    def forward(self, x):
        return self.net(x)

print("MLP params:", count_params(MLP()))
print("CNN params:", count_params(CNN()))
