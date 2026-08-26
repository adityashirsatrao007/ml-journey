import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# CNN on MNIST
# after feedforward, let's see how much better conv layers are

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_data = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_data = datasets.MNIST('./data', train=False, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000)

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # conv block 1
        # input: (1, 28, 28)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)  # -> (16, 28, 28)
        self.pool = nn.MaxPool2d(2, 2)  # -> (16, 14, 14)

        # conv block 2
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)  # -> (32, 14, 14)
        # after pool: (32, 7, 7)

        # FC layers
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

        # debug: print shapes to make sure nothing is broken
        # print(f"after conv1: {self.relu(self.conv1(torch.randn(1, 1, 28, 28))).shape}")
        # print(f"after pool: {self.pool(self.relu(self.conv1(torch.randn(1, 1, 28, 28)))).shape}")

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # (batch, 16, 14, 14)
        x = self.pool(self.relu(self.conv2(x)))  # (batch, 32, 7, 7)
        x = x.view(x.size(0), -1)  # flatten: (batch, 32*7*7) = (batch, 1568)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

model = SimpleCNN().to(device := torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
print(f"device: {device}")
print(f"params: {sum(p.numel() for p in model.parameters()):,}")

# quick shape check before training
dummy = torch.randn(1, 1, 28, 28).to(device)
out = model(dummy)
print(f"output shape: {out.shape}")  # should be (1, 10)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# train
epochs = 5
for epoch in range(epochs):
    model.train()
    correct = 0
    total = 0
    total_loss = 0

    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(output, 1)
        correct += (predicted == batch_y).sum().item()
        total += batch_y.size(0)

    # eval
    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            output = model(batch_x)
            _, predicted = torch.max(output, 1)
            test_correct += (predicted == batch_y).sum().item()
            test_total += batch_y.size(0)

    print(f"epoch {epoch+1}/{epochs} | loss: {total_loss/len(train_loader):.4f} | "
          f"train: {100*correct/total:.1f}% | test: {100*test_correct/test_total:.1f}%")

print(f"\nfinal test accuracy: {100*test_correct/test_total:.1f}%")
# CNNs usually hit ~99% on MNIST. way better than the feedforward's ~97%.

# TODO: add confusion matrix to see which digits are confused
# TODO: try different kernel sizes (5x5 vs 3x3)
# TODO: add batch normalization between conv layers
# TODO: visualize the learned filters with matplotlib
