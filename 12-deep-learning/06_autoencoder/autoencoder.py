import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# autoencoder - compress and reconstruct MNIST
# the idea is simple: learn to encode 784 dims down to 32, then decode back

transform = transforms.Compose([
    transforms.ToTensor(),
])

train_data = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_data = datasets.MNIST('./data', train=False, transform=transform)

train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
test_loader = DataLoader(test_data, batch_size=128)

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        # encoder: compress 784 -> 128 -> 32
        self.encoder = nn.Sequential(
            nn.Linear(28*28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),  # latent space - only 32 dims!
        )
        # decoder: reconstruct 32 -> 128 -> 784
        self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28*28),
            nn.Sigmoid()  # sigmoid because pixel values are 0-1
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)  # flatten: (batch, 784)
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed.view(-1, 1, 28, 28)  # reshape back to image

model = Autoencoder().to(device := torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
print(f"device: {device}")
print(f"params: {sum(p.numel() for p in model.parameters()):,}")

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# train
epochs = 10
for epoch in range(epochs):
    model.train()
    total_loss = 0

    for batch_x, _ in train_loader:  # note: we ignore labels! unsupervised
        batch_x = batch_x.to(device)

        optimizer.zero_grad()
        reconstructed = model(batch_x)
        loss = criterion(reconstructed, batch_x)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"epoch {epoch+1}/{epochs} | loss: {avg_loss:.4f}")

# save some reconstructions for visualization
print("\ngenerating reconstruction samples...")
model.eval()
test_batch = next(iter(test_loader))[0][:8].to(device)

with torch.no_grad():
    reconstructed = model(test_batch)

# save comparison plot
fig, axes = plt.subplots(2, 8, figsize=(12, 3))
for i in range(8):
    # original
    axes[0, i].imshow(test_batch[i].cpu().squeeze(), cmap='gray')
    axes[0, i].axis('off')
    if i == 0:
        axes[0, i].set_title('original')

    # reconstructed
    axes[1, i].imshow(reconstructed[i].cpu().squeeze(), cmap='gray')
    axes[1, i].axis('off')
    if i == 0:
        axes[1, i].set_title('reconstructed')

plt.tight_layout()
plt.savefig('reconstructions.png', dpi=100)
print("saved reconstructions.png")
print("if the reconstructions look blurry, that's normal - we compressed 784 dims to 32!")

# TODO: make this a variational autoencoder (VAE) for generation
# TODO: add denoising - corrupt input, train to reconstruct clean version
# TODO: interpolate in latent space between two digits
# TODO: try convolutional autoencoder for better reconstruction
