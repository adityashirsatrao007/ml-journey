"""
CNN on MNIST — training + visualization of conv filters and feature maps.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

# --- Model ---
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # two conv layers + two fc layers
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)  # 16 filters, 3x3
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        # save feature maps for visualization
        self.feat1 = self.relu(self.conv1(x))  # shape: (16, 28, 28)
        self.feat2 = self.relu(self.conv2(self.pool(self.feat1)))  # (32, 14, 14)
        x = self.pool(self.feat1)  # (16, 14, 14)
        x = self.pool(self.feat2)  # (32, 7, 7)
        x = x.view(-1, 32 * 7 * 7)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def train(model, train_loader, optimizer, criterion, epochs=5):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = output.max(1)
            correct += predicted.eq(target).sum().item()
            total += target.size(0)

            # debug print every 100 batches
            if batch_idx % 100 == 0:
                print(f"  batch {batch_idx}/{len(train_loader)}, loss: {loss.item():.4f}")

        acc = 100.0 * correct / total
        print(f"Epoch {epoch+1}/{epochs} — loss: {total_loss/len(train_loader):.4f}, acc: {acc:.2f}%")


def evaluate(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            _, predicted = output.max(1)
            correct += predicted.eq(target).sum().item()
            total += target.size(0)
    print(f"\nTest accuracy: {100.0 * correct / total:.2f}%")


def visualize_filters(model):
    # first conv layer filters — should learn edge detectors
    filters = model.conv1.weight.data.numpy()
    fig, axes = plt.subplots(2, 8, figsize=(12, 3))
    for i, ax in enumerate(axes.flat):
        if i < filters.shape[0]:
            ax.imshow(filters[i, 0], cmap='gray')
        ax.axis('off')
    plt.suptitle("Conv1 Filters (should look like edge detectors)")
    plt.tight_layout()
    plt.savefig("conv1_filters.png", dpi=100)
    plt.show()
    print("saved conv1_filters.png")


def visualize_feature_maps(model, sample_image):
    # pass one image through and grab the feature maps
    model.eval()
    with torch.no_grad():
        _ = model(sample_image.unsqueeze(0))

    # show 8 feature maps from conv1
    feat = model.feat1[0].numpy()
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for i, ax in enumerate(axes.flat):
        if i < feat.shape[0]:
            ax.imshow(feat[i], cmap='viridis')
        ax.axis('off')
    plt.suptitle("Feature Maps from Conv1")
    plt.tight_layout()
    plt.savefig("feature_maps.png", dpi=100)
    plt.show()
    print("saved feature_maps.png")


def main():
    # data loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_set = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_set = datasets.MNIST('./data', train=False, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000)

    print("=== Training CNN on MNIST ===")
    model = SimpleCNN()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    train(model, train_loader, optimizer, criterion, epochs=5)
    evaluate(model, test_loader)

    # visualize
    print("\n=== Visualizing learned filters ===")
    visualize_filters(model)

    # grab one test image for feature map visualization
    sample = test_set[0][0]
    visualize_feature_maps(model, sample)

    # TODO: try adding dropout to see if it helps
    # TODO: visualize conv2 filters too
    # TODO: try different filter sizes (5x5 instead of 3x3)


if __name__ == "__main__":
    main()
