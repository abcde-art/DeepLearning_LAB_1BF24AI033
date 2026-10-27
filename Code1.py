import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import huggingface_hub

# 1. Hardware & Device Setup
# Supports GPU execution (recommended) and falls back to CPU if unavailable
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Executing on device: {device}")
print(f"Hugging Face Hub version: {huggingface_hub._version_}")

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# 2. Load CIFAR-10 via Hugging Face Datasets
print("Downloading/Loading CIFAR-10 dataset from Hugging Face...")
raw_dataset = load_dataset("uoft-cs/cifar10")

# Extract the exact required subsets:
# 10,000 training images, 2,000 validation images, and 2,000 test images
train_hf = raw_dataset["train"].select(range(10000))
val_hf = raw_dataset["train"].select(range(10000, 12000))
test_hf = raw_dataset["test"].select(range(2000))

print(f"Dataset subsets -> Train: {len(train_hf)}, Validation: {len(val_hf)}, Test: {len(test_hf)}")

# 3. Custom PyTorch Dataset using Pillow and NumPy
class CIFAR10SubsetDataset(Dataset):
    def _init_(self, hf_subset):
        self.hf_subset = hf_subset

    def _len_(self):
        return len(self.hf_subset)

    def _getitem_(self, idx):
        item = self.hf_subset[idx]
        img = item["img"]  # PIL Image object
        label = item["label"]

        # Ensure image is in RGB format using Pillow
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert("RGB")

        # Convert PIL Image to NumPy array and normalize pixel values to [-1.0, 1.0]
        img_np = np.array(img, dtype=np.float32) / 255.0
        img_np = (img_np - 0.5) / 0.5

        # Rearrange dimensions from (Height, Width, Channels) to PyTorch's (Channels, Height, Width)
        img_np = np.transpose(img_np, (2, 0, 1))

        # Convert to PyTorch tensors
        image_tensor = torch.from_numpy(img_np)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return image_tensor, label_tensor

# Create Dataset and DataLoader instances
batch_size = 64
train_loader = DataLoader(CIFAR10SubsetDataset(train_hf), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(CIFAR10SubsetDataset(val_hf), batch_size=batch_size, shuffle=False)
test_loader = DataLoader(CIFAR10SubsetDataset(test_hf), batch_size=batch_size, shuffle=False)

# 4. Define the Basic Convolutional Neural Network (CNN)
class BasicCNN(nn.Module):
    def _init_(self, num_classes=10):
        super(BasicCNN, self)._init_()
        self.features = nn.Sequential(
            # Block 1: Input (3, 32, 32) -> Output (32, 16, 16)
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: Input (32, 16, 16) -> Output (64, 8, 8)
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: Input (64, 8, 8) -> Output (128, 4, 4)
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = BasicCNN(num_classes=10).to(device)

# 5. Loss Function and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 6. Training and Validation Loop
num_epochs = 10
train_losses, val_losses = [], []
train_accs, val_accs = [], []

def evaluate(loader):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return running_loss / total, (correct / total) * 100.0

print("\nStarting training...")
for epoch in range(1, num_epochs + 1):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / total
    train_acc = (correct / total) * 100.0
    val_loss, val_acc = evaluate(val_loader)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    print(f"Epoch [{epoch:02d}/{num_epochs:02d}] | "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

# 7. Final Evaluation on the 2,000 Test Images
test_loss, test_acc = evaluate(test_loader)
print(f"\nFinal Test Results (2,000 images) -> Loss: {test_loss:.4f} | Accuracy: {test_acc:.2f}%")

# 8. Plot Training and Validation Metrics using Matplotlib
epochs_range = range(1, num_epochs + 1)
plt.figure(figsize=(12, 5))

# Plot Loss
plt.subplot(1, 2, 1)
plt.plot(epochs_range, train_losses, label="Train Loss", marker="o")
plt.plot(epochs_range, val_losses, label="Validation Loss", marker="o")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

# Plot Accuracy
plt.subplot(1, 2, 2)
plt.plot(epochs_range, train_accs, label="Train Accuracy", marker="o")
plt.plot(epochs_range, val_accs, label="Validation Accuracy", marker="o")
plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("cnn_part1_metrics.png")
plt.show()