"""MNIST classification with a from-scratch MLP and a PyTorch MLP."""
import gzip
import struct
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DATA = Path(__file__).parent / "archive"
EPOCHS, BATCH, HIDDEN, SEED = 5, 128, 128, 42

###### Person one ######################

def read_idx(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic == 2051:
            rows, cols = struct.unpack(">II", f.read(8))
            return np.frombuffer(f.read(), np.uint8).reshape(n, rows * cols)
        if magic == 2049:
            return np.frombuffer(f.read(), np.uint8)
    raise ValueError(f"Invalid MNIST IDX file: {path}")


def load_mnist():
    # Accept the flat files supplied with the project or their nested copies.
    def locate(name):
        matches = [
            path for path in DATA.rglob(name)
            if path.is_file()
        ]

        if not matches:
            raise FileNotFoundError(f"Missing {name} under {DATA}")

        return matches[0]

    x = read_idx(locate("train-images-idx3-ubyte"))
    y = read_idx(locate("train-labels-idx1-ubyte"))
    xt = read_idx(locate("t10k-images-idx3-ubyte"))
    yt = read_idx(locate("t10k-labels-idx1-ubyte"))

    return x, y.astype(np.int64), xt, yt.astype(np.int64)


def extract_features(images):
    """Flatten each 28x28 image and scale pixel intensities to [0, 1]."""
    return images.reshape(len(images), -1).astype(np.float32) / 255.0


###### Person Two  ######################

def train_scratch(x, y, xv, yv):
    rng = np.random.default_rng(SEED)
    w1 = rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], HIDDEN)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    w2 = rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, 10)).astype(np.float32)
    b2 = np.zeros(10, np.float32)
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}

    def evaluate(a, labels):
        h = np.maximum(0, a @ w1 + b1)
        z = h @ w2 + b2
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
        loss = -np.log(p[np.arange(len(labels)), labels] + 1e-12).mean()
        return loss, (p.argmax(1) == labels).mean()

    for _ in range(EPOCHS):
        order = rng.permutation(len(x))
        for start in range(0, len(x), BATCH):
            ids = order[start:start + BATCH]
            xb, yb = x[ids], y[ids]
            h0 = xb @ w1 + b1; h = np.maximum(0, h0)
            z = h @ w2 + b2; z -= z.max(axis=1, keepdims=True)
            p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
            dz = p; dz[np.arange(len(yb)), yb] -= 1; dz /= len(yb)
            dw2, db2 = h.T @ dz, dz.sum(0)
            dh = dz @ w2.T; dh[h0 <= 0] = 0
            dw1, db1 = xb.T @ dh, dh.sum(0)
            lr = 0.08
            w1 -= lr * dw1; b1 -= lr * db1
            w2 -= lr * dw2; b2 -= lr * db2
        loss, acc = evaluate(x, y); vl, va = evaluate(xv, yv)
        for key, value in zip(history, (loss, vl, acc, va)):
            history[key].append(float(value))
    return (w1, b1, w2, b2), history


def predict(sample, model):
    """Print and return the predicted digit for one image or feature vector."""
    w1, b1, w2, b2 = model
    x = extract_features(np.asarray(sample)[None]) if np.asarray(sample).ndim == 2 else np.asarray(sample, np.float32).reshape(1, -1)
    label = int(np.argmax(np.maximum(0, x @ w1 + b1) @ w2 + b2))
    print(f"Predicted class: {label}")
    return label

###### Person Three ######################
class BuiltInMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(784, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 10))

    def forward(self, x):
        return self.layers(x)


def train_builtin(x, y, xv, yv):
    torch.manual_seed(SEED)
    model = BuiltInMLP()
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=BATCH, shuffle=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.08)
    loss_fn = nn.CrossEntropyLoss()
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(); loss_fn(model(xb), yb).backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            for a, labels, lk, ak in ((x, y, "loss", "accuracy"), (xv, yv, "val_loss", "val_accuracy")):
                logits = model(torch.from_numpy(a)); history[lk].append(float(loss_fn(logits, torch.from_numpy(labels))))
                history[ak].append(float((logits.argmax(1).numpy() == labels).mean()))
    return model, history


def plot_results(histories, path="training_curves.png"):
    """Plot training/validation losses and accuracies in separate figures."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, h in histories.items():
        axes[0].plot(h["loss"], label=f"{name} train")
        axes[0].plot(h["val_loss"], "--", label=f"{name} validation")
        axes[1].plot(h["accuracy"], label=f"{name} train")
        axes[1].plot(h["val_accuracy"], "--", label=f"{name} validation")
    axes[0].set(title="Training and validation loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(title="Training and validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    for ax in axes:
        ax.legend(fontsize=8); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

###### Person Four ######################
def save_report(y, predictions, histories, path="comparison_report.pdf"):
    with PdfPages(path) as pdf:
        fig, ax = plt.subplots(figsize=(8.3, 11.7)); ax.axis("off")
        scores = {name: float((pred == y).mean()) for name, pred in predictions.items()}
        best = max(scores, key=scores.get)
        lines = ["MNIST model comparison", f"Best model by test accuracy: {best} ({scores[best]:.4f})", "", "Test classification reports"]
        for name, pred in predictions.items():
            lines.extend(["", name, classification_report(y, pred, digits=4, zero_division=0)])
        ax.text(.04, .97, "\n".join(lines), va="top", family="monospace", fontsize=8)
        pdf.savefig(fig); plt.close(fig)
        for name, pred in predictions.items():
            fig, ax = plt.subplots(figsize=(7, 6))
            ConfusionMatrixDisplay.from_predictions(y, pred, ax=ax, cmap="Blues", colorbar=False)
            ax.set_title(f"{name} confusion matrix"); fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for name, h in histories.items():
            axes[0].plot(h["loss"], label=f"{name} train"); axes[0].plot(h["val_loss"], "--", label=f"{name} validation")
            axes[1].plot(h["accuracy"], label=f"{name} train"); axes[1].plot(h["val_accuracy"], "--", label=f"{name} validation")
        axes[0].set_title("Loss"); axes[1].set_title("Accuracy")
        for ax in axes: ax.set_xlabel("Epoch"); ax.legend(fontsize=7); ax.grid(alpha=.25)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(2)
    xraw, yraw, xt_raw, yt = load_mnist()
    # Keep the run practical while retaining a stratified validation split.
    xraw, yraw = xraw[:20000], yraw[:20000]
    x, xv, y, yv = train_test_split(extract_features(xraw), yraw, test_size=.2, random_state=SEED, stratify=yraw)
    xt = extract_features(xt_raw)
    scratch, hs = train_scratch(x, y, xv, yv)
    builtin, hb = train_builtin(x, y, xv, yv)
    ps = np.argmax(np.maximum(0, xt @ scratch[0] + scratch[1]) @ scratch[2] + scratch[3], axis=1)
    with torch.no_grad():
        pb = builtin(torch.from_numpy(xt)).argmax(1).numpy()
    predictions = {"From scratch MLP": ps, "PyTorch MLP": pb}
    histories = {"From scratch": hs, "PyTorch": hb}
    plot_results(histories)
    save_report(yt, predictions, histories)
    print("Test accuracies:", {name: float((pred == yt).mean()) for name, pred in predictions.items()})
