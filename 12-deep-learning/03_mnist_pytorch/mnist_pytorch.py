import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# MNIST with a basic feedforward net
# after numpy backprop, this feels like cheating

# load data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST mean/std
])

train_data = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_data = datasets.MNIST('./data', train=False, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000)

# debug: check a batch shape
sample, labels = next(iter(train_loader))
print(f"batch shape: {sample.shape}")  # torch.Size([64, 1, 28, 28])
print(f"label shape: {labels.shape}")  # torch.Size([64])

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        self.relu = nn.ReLU()
        # TODO: try adding dropout(0.2) between layers

    def forward(self, x):
        x = self.flatten(x)  # (batch, 1, 28, 28) -> (batch, 784)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)  # no softmax, CrossEntropyLoss handles it

model = SimpleNet()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
print(f"\nusing device: {device}")
print(f"model params: {sum(p.numel() for p in model.parameters()):,}")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# training
epochs = 5
for epoch in range(epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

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

    train_acc = 100 * correct / total
    avg_loss = total_loss / len(train_loader)

    # evaluate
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

    test_acc = 100 * test_correct / test_total
    print(f"epoch {epoch+1}/{epochs} | loss: {avg_loss:.4f} | train acc: {train_acc:.1f}% | test acc: {test_acc:.1f}%")

print(f"\nfinal test accuracy: {test_acc:.1f}%")
# should get ~97% with this architecture. not bad for 30 lines.

# TODO: save model with torch.save(model.state_dict(), 'mnist_model.pth')
# TODO: add confusion matrix visualization
# TODO: try with nn.Sequential for cleaner code
