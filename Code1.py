import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from datasets import load_dataset
from huggingface_hub import HfApi, DatasetCard, ModelCard

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print("\n" + "=" * 70)
print("1. HUGGING FACE HUB")
print("=" * 70)

DATASET_ID = "uoft-cs/cifar10"
MODEL_ID = "microsoft/resnet-18"

try:
    api = HfApi()
    info = api.dataset_info(DATASET_ID)
    print(f"Dataset repo : {info.id}")
    print(f"Downloads    : {info.downloads}")
    print(f"Tags (first 8): {info.tags[:8]}")

    card = DatasetCard.load(DATASET_ID)
    print("\n--- Dataset card (first 700 chars) ---")
    print(card.content[:700])
except Exception as e:
    print(f"[Skipped dataset card: {e}]")

try:
    mcard = ModelCard.load(MODEL_ID)
    print(f"\n--- Model card for {MODEL_ID} ---")
    print("Metadata:", {k: mcard.data.to_dict().get(k) for k in ("license", "tags", "datasets")})
    print("Description (first 400 chars):")
    print(mcard.text[:400])
except Exception as e:
    print(f"[Skipped model card: {e}]")

print("\n" + "=" * 70)
print("2. CONVOLUTION AND MAX-POOLING WITH NUMPY")
print("=" * 70)


def output_size(n, k, stride=1, padding=0):
    return (n + 2 * padding - k) // stride + 1


def conv2d_single(x, kernel, stride=1, padding=0):
    kh, kw = kernel.shape
    if padding > 0:
        x = np.pad(x, ((padding, padding), (padding, padding)), mode="constant")
    h, w = x.shape
    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1
    out = np.zeros((out_h, out_w), dtype=np.float64)
    for i in range(out_h):
        for j in range(out_w):
            patch = x[i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[i, j] = np.sum(patch * kernel)
    return out


def maxpool2d_single(x, size=2, stride=2):
    h, w = x.shape
    out_h = (h - size) // stride + 1
    out_w = (w - size) // stride + 1
    out = np.zeros((out_h, out_w), dtype=x.dtype)
    for i in range(out_h):
        for j in range(out_w):
            out[i, j] = x[i * stride:i * stride + size, j * stride:j * stride + size].max()
    return out


small = np.array([
    [1, 2, 3, 0, 1, 2],
    [4, 5, 6, 1, 0, 3],
    [7, 8, 9, 2, 1, 0],
    [1, 0, 1, 3, 4, 5],
    [2, 1, 0, 6, 7, 8],
    [3, 2, 1, 9, 8, 7],
], dtype=np.float64)

edge_kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1],
], dtype=np.float64)

conv_out = conv2d_single(small, edge_kernel, stride=1, padding=0)
pool_out = maxpool2d_single(conv_out, size=2, stride=2)

print("Input (6x6):\n", small)
print("\nKernel (3x3):\n", edge_kernel)
print("\nConvolution output (stride=1, padding=0) -> shape", conv_out.shape, "\n", conv_out)
print("\nMax-pool 2x2 (stride=2) -> shape", pool_out.shape, "\n", pool_out)

t_in = torch.tensor(small).view(1, 1, 6, 6)
t_k = torch.tensor(edge_kernel).view(1, 1, 3, 3)
t_conv = F.conv2d(t_in, t_k, stride=1, padding=0)
t_pool = F.max_pool2d(t_conv, kernel_size=2, stride=2)

assert np.allclose(conv_out, t_conv.squeeze().numpy()), "Convolution mismatch!"
assert np.allclose(pool_out, t_pool.squeeze().numpy()), "Max-pool mismatch!"
print("\n[OK] NumPy convolution and max-pooling match PyTorch.")

print("\n" + "=" * 70)
print("3. KERNEL SIZE, STRIDE, PADDING")
print("=" * 70)

N = 32
print(f"Input size: {N}x{N}\n")
print(f"{'kernel':>6} {'stride':>6} {'padding':>7} {'predicted':>10} {'NumPy':>8} {'PyTorch':>8}")
test_img = np.random.rand(N, N)
for k, s, p in [(3, 1, 0), (3, 1, 1), (3, 2, 1), (5, 1, 0), (5, 1, 2), (5, 2, 2), (7, 3, 0)]:
    pred = output_size(N, k, s, p)
    ker = np.ones((k, k)) / (k * k)
    got = conv2d_single(test_img, ker, stride=s, padding=p).shape[0]
    tgot = F.conv2d(torch.tensor(test_img).view(1, 1, N, N),
                    torch.tensor(ker).view(1, 1, k, k), stride=s, padding=p).shape[-1]
    print(f"{k:>6} {s:>6} {p:>7} {pred:>10} {got:>8} {tgot:>8}")
    assert pred == got == tgot

print("\nTakeaways:")
print(" - Larger kernel  -> smaller output, bigger receptive field.")
print(" - Larger stride  -> output shrinks roughly by the stride factor.")
print(" - Padding p=(k-1)/2 with stride 1 ('same' padding) keeps the size unchanged.")

toy = np.zeros((16, 16))
toy[4:12, 4:12] = 1.0
fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
settings = [("Input 16x16", toy),
            ("k=3, s=1, p=0", conv2d_single(toy, edge_kernel, 1, 0)),
            ("k=3, s=1, p=1", conv2d_single(toy, edge_kernel, 1, 1)),
            ("k=3, s=2, p=1", conv2d_single(toy, edge_kernel, 2, 1))]
for ax, (title, im) in zip(axes, settings):
    ax.imshow(im, cmap="gray")
    ax.set_title(f"{title}\nshape={im.shape}", fontsize=9)
    ax.axis("off")
plt.suptitle("Effect of stride and padding (vertical-edge kernel)")
plt.tight_layout()
plt.savefig("conv_exploration.png", dpi=120)
plt.show()

print("\n" + "=" * 70)
print("4. CIFAR-10 SUBSETS -> TENSORS")
print("=" * 70)

N_TRAIN, N_VAL, N_TEST = 10_000, 2_000, 2_000

ds = load_dataset(DATASET_ID)
print(ds)
class_names = ds["train"].features["label"].names
print("Classes:", class_names)

train_pool = ds["train"].shuffle(seed=SEED).select(range(N_TRAIN + N_VAL))
train_hf = train_pool.select(range(N_TRAIN))
val_hf = train_pool.select(range(N_TRAIN, N_TRAIN + N_VAL))
test_hf = ds["test"].shuffle(seed=SEED).select(range(N_TEST))

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def to_tensors(hf_split):
    imgs = np.stack([np.array(im.convert("RGB")) for im in hf_split["img"]])
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
    x = (x - MEAN) / STD
    y = torch.tensor(hf_split["label"], dtype=torch.long)
    return x, y


x_train, y_train = to_tensors(train_hf)
x_val, y_val = to_tensors(val_hf)
x_test, y_test = to_tensors(test_hf)

print(f"Train: {tuple(x_train.shape)}  Val: {tuple(x_val.shape)}  Test: {tuple(x_test.shape)}")

BATCH = 128
train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=BATCH, shuffle=True)
val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=256)
test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=256)

print("\n" + "=" * 70)
print("5. BASIC CNN")
print("=" * 70)


class BasicCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = BasicCNN().to(device)
print(model)
print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

with torch.no_grad():
    z = torch.zeros(1, 3, 32, 32, device=device)
    for layer in model.features:
        z = layer(z)
        print(f"  {layer.__class__.__name__:<10} -> {tuple(z.shape)}")

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


def run_epoch(loader, train=False):
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
            n += xb.size(0)
    return total_loss / n, correct / n


EPOCHS = 20
history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val, best_state = 0.0, None

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = run_epoch(train_loader, train=True)
    va_loss, va_acc = run_epoch(val_loader, train=False)
    history["train_loss"].append(tr_loss)
    history["val_loss"].append(va_loss)
    history["train_acc"].append(tr_acc)
    history["val_acc"].append(va_acc)
    if va_acc > best_val:
        best_val = va_acc
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"Epoch {epoch:02d}/{EPOCHS} | train loss {tr_loss:.4f} acc {tr_acc:.3f} "
          f"| val loss {va_loss:.4f} acc {va_acc:.3f}")

model.load_state_dict(best_state)

print("\n" + "=" * 70)
print("6. EVALUATION")
print("=" * 70)

test_loss, test_acc = run_epoch(test_loader, train=False)
print(f"Best val acc: {best_val:.3f} | Test loss: {test_loss:.4f} | Test acc: {test_acc:.3f}")

epochs_range = range(1, EPOCHS + 1)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(epochs_range, history["train_loss"], label="train")
ax[0].plot(epochs_range, history["val_loss"], label="validation")
ax[0].set_title("Loss")
ax[0].set_xlabel("Epoch")
ax[0].legend()
ax[1].plot(epochs_range, history["train_acc"], label="train")
ax[1].plot(epochs_range, history["val_acc"], label="validation")
ax[1].set_title("Accuracy")
ax[1].set_xlabel("Epoch")
ax[1].legend()
plt.suptitle("Learning curves (a widening train/val gap indicates overfitting)")
plt.tight_layout()
plt.savefig("learning_curves.png", dpi=120)
plt.show()

model.eval()
all_preds, all_probs = [], []
with torch.no_grad():
    for xb, _ in test_loader:
        logits = model(xb.to(device))
        all_probs.append(F.softmax(logits, dim=1).cpu())
        all_preds.append(logits.argmax(1).cpu())
preds = torch.cat(all_preds).numpy()
probs = torch.cat(all_probs).numpy()
labels = y_test.numpy()

cm = np.zeros((10, 10), dtype=int)
for t, p in zip(labels, preds):
    cm[t, p] += 1

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(10))
ax.set_yticks(range(10))
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Confusion matrix (test set)")
for i in range(10):
    for j in range(10):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
plt.colorbar(im)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
plt.show()

per_class_acc = cm.diagonal() / cm.sum(axis=1)
print("\nPer-class accuracy:")
for name, acc in zip(class_names, per_class_acc):
    print(f"  {name:<12} {acc:.3f}")
off = cm.copy()
np.fill_diagonal(off, 0)
i, j = np.unravel_index(off.argmax(), off.shape)
print(f"\nMost common confusion: true '{class_names[i]}' predicted as '{class_names[j]}' ({off[i, j]} times)")

def denorm(x):
    return (x * STD[0] + MEAN[0]).clamp(0, 1).permute(1, 2, 0).numpy()

idx = np.random.choice(len(labels), 16, replace=False)
fig, axes = plt.subplots(4, 4, figsize=(9, 9))
for ax, k in zip(axes.ravel(), idx):
    ax.imshow(denorm(x_test[k]))
    ok = preds[k] == labels[k]
    ax.set_title(f"T: {class_names[labels[k]]}\nP: {class_names[preds[k]]} ({probs[k].max():.2f})",
                 color="green" if ok else "red", fontsize=8)
    ax.axis("off")
plt.suptitle("Example predictions (T = true, P = predicted, confidence in parentheses)")
plt.tight_layout()
plt.savefig("example_predictions.png", dpi=120)
plt.show()

print("\nDone. Saved: conv_exploration.png, learning_curves.png, "
      "confusion_matrix.png, example_predictions.png")