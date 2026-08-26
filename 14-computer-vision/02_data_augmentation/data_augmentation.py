"""
Data Augmentation from Scratch — implement flip, rotate, crop, brightness.
Compare training with and without augmentation.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# --- Augmentation functions (numpy) ---
def random_flip(image, p=0.5):
    """random horizontal flip"""
    if np.random.random() < p:
        return np.flip(image, axis=2).copy()  # axis=2 for width
    return image

def random_rotate(image, max_angle=15):
    """random rotation (simple nearest neighbor)"""
    angle = np.random.uniform(-max_angle, max_angle)
    # just shift pixels for now — scipy would be better but keeping it simple
    from scipy.ndimage import rotate as scipy_rotate
    rotated = scipy_rotate(image, angle, reshape=False, order=0)
    return rotated

def random_crop(image, crop_size=28, padding=4):
    """random crop with padding"""
    # add padding
    padded = np.pad(image, ((padding, padding), (padding, padding), (0, 0)), mode='constant')
    # random crop
    h, w = padded.shape[0], padded.shape[1]
    top = np.random.randint(0, h - crop_size + 1)
    left = np.random.randint(0, w - crop_size + 1)
    return padded[top:top+crop_size, left:left+crop_size]

def random_brightness(image, factor_range=(0.7, 1.3)):
    """random brightness adjustment"""
    factor = np.random.uniform(*factor_range)
    return np.clip(image * factor, 0, 1)


def augment_batch(images):
    """apply random augmentation to a batch of images"""
    augmented = []
    for img in images:
        # apply each augmentation with some probability
        img = random_flip(img, p=0.5)
        img = random_rotate(img, max_angle=10)
        img = random_brightness(img, factor_range=(0.8, 1.2))
        augmented.append(img)
    return np.array(augmented)


# --- Simple CNN (same as before but smaller for speed) ---
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(8 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = x.view(-1, 8 * 7 * 7)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def train_model(model, train_loader, optimizer, criterion, epochs=3):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        for data, target in train_loader:
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = output.max(1)
            correct += predicted.eq(target).sum().item()
            total += target.size(0)

        acc = 100.0 * correct / total
        print(f"  Epoch {epoch+1}/{epochs} — loss: {total_loss/len(train_loader):.4f}, acc: {acc:.2f}%")
    return acc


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
    return 100.0 * correct / total


def visualize_augmentations():
    """show original vs augmented images"""
    # load one image
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    img = dataset[0][0].numpy().transpose(1, 2, 0)  # (28, 28, 1)

    # apply each augmentation separately
    flipped = random_flip(img)
    rotated = random_rotate(img, max_angle=20)
    bright = random_brightness(img, factor_range=(0.5, 1.5))

    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    axes[0].imshow(img.squeeze(), cmap='gray')
    axes[0].set_title("Original")
    axes[1].imshow(flipped.squeeze(), cmap='gray')
    axes[1].set_title("Flipped")
    axes[2].imshow(rotated.squeeze(), cmap='gray')
    axes[2].set_title("Rotated")
    axes[3].imshow(bright.squeeze(), cmap='gray')
    axes[3].set_title("Brightness")
    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig("augmentation_examples.png", dpi=100)
    plt.show()
    print("saved augmentation_examples.png")


def main():
    # data
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_set = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_set = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000)

    # --- WITHOUT augmentation ---
    print("=== Training WITHOUT augmentation ===")
    model_no_aug = SmallCNN()
    optimizer = optim.Adam(model_no_aug.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    train_loader_no_aug = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)
    acc_no_aug = train_model(model_no_aug, train_loader_no_aug, optimizer, criterion, epochs=3)
    test_no_aug = evaluate(model_no_aug, test_loader)
    print(f"  Test accuracy (no aug): {test_no_aug:.2f}%\n")

    # --- WITH augmentation ---
    print("=== Training WITH augmentation ===")
    model_aug = SmallCNN()
    optimizer = optim.Adam(model_aug.parameters(), lr=0.001)

    # custom dataset with augmentation
    augmented_set = datasets.MNIST('./data', train=True, download=True, transform=transform)

    # wrap with augmentation — apply random flip during training
    class AugmentedMNIST(torch.utils.data.Dataset):
        def __init__(self, base_dataset, augment=True):
            self.base = base_dataset
            self.augment = augment
        def __len__(self):
            return len(self.base)
        def __getitem__(self, idx):
            img, label = self.base[idx]
            if self.augment:
                img_np = img.numpy().transpose(1, 2, 0)
                img_np = random_flip(img_np, p=0.5)
                img_np = random_brightness(img_np, factor_range=(0.8, 1.2))
                img = torch.from_numpy(img_np.transpose(2, 0, 1)).float()
            return img, label

    augmented_loader = torch.utils.data.DataLoader(
        AugmentedMNIST(augmented_set), batch_size=64, shuffle=True
    )
    acc_aug = train_model(model_aug, augmented_loader, optimizer, criterion, epochs=3)
    test_aug = evaluate(model_aug, test_loader)
    print(f"  Test accuracy (with aug): {test_aug:.2f}%\n")

    # comparison
    print("=== Comparison ===")
    print(f"  Without augmentation: {test_no_aug:.2f}%")
    print(f"    With augmentation: {test_aug:.2f}%")
    print(f"  Improvement: {test_aug - test_no_aug:+.2f}%")

    # visualize
    visualize_augmentations()

    # TODO: add random crop augmentation
    # TODO: try rotation with scipy (needs scipy installed)
    # TODO: experiment with different augmentation strengths
    # TODO: compare with torchvision.transforms augmentation


if __name__ == "__main__":
    main()
