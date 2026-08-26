import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# LSTM for sentiment analysis
# the gating mechanism took me 3 reads to understand. still not sure i get it.

# synthetic sentiment data (positive/negative reviews as token sequences)
# in real life you'd use torchtext or load IMDB
vocab_size = 5000
embed_dim = 64
hidden_dim = 128
num_classes = 2

# fake data - sequences of word indices, labels 0/1
np.random.seed(42)
train_data = [
    (torch.randint(0, vocab_size, (20,)), torch.tensor(1)),  # positive
    (torch.randint(0, vocab_size, (15,)), torch.tensor(0)),  # negative
    (torch.randint(0, vocab_size, (25,)), torch.tensor(1)),
    (torch.randint(0, vocab_size, (18,)), torch.tensor(0)),
] * 100  # repeat to have enough samples

# TODO: replace with actual IMDB dataset loading
# from torchtext.datasets import IMDB

class SentimentLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, num_layers=2)
        # num_layers=2 means stacked LSTM - deeper = more expressive (maybe)
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        # x shape: (batch, seq_len) of word indices
        embeds = self.dropout(self.embedding(x))  # (batch, seq_len, embed_dim)

        # LSTM forward
        # output: (batch, seq_len, hidden_dim) - all hidden states
        # h_n: (num_layers, batch, hidden_dim) - final hidden state
        # c_n: (num_layers, batch, hidden_dim) - final cell state
        output, (h_n, c_n) = self.lstm(embeds)

        # debug: check shapes
        # print(f"lstm output: {output.shape}")  # (batch, seq_len, 128)
        # print(f"h_n: {h_n.shape}")  # (2, batch, 128)

        # use last hidden state for classification
        last_hidden = h_n[-1]  # (batch, hidden_dim) - take top layer
        out = self.dropout(last_hidden)
        return self.fc(out)

model = SentimentLSTM()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# train
print("training LSTM sentiment model...")
for epoch in range(10):
    model.train()
    total_loss = 0
    correct = 0

    for seq, label in train_data:
        seq, label = seq.unsqueeze(0).to(device), label.unsqueeze(0).to(device)

        optimizer.zero_grad()
        output = model(seq)
        loss = criterion(output, label)
        loss.backward()

        # gradient clipping - prevents exploding gradients in RNNs
        # learned this the hard way when loss became NaN
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(output, 1)
        correct += (predicted == label).item()

    acc = 100 * correct / len(train_data)
    print(f"epoch {epoch+1:2d} | loss: {total_loss/len(train_data):.4f} | acc: {acc:.1f}%")

# test with a sample
print("\nsample predictions:")
model.eval()
with torch.no_grad():
    for i in range(4):
        seq, label = train_data[i]
        seq = seq.unsqueeze(0).to(device)
        output = model(seq)
        _, predicted = torch.max(output, 1)
        print(f"  seq {i+1}: predicted={predicted.item()}, actual={label.item()}")

# TODO: add real IMDB data loading with padding/packing
# TODO: try bidirectional LSTM: nn.LSTM(..., bidirectional=True)
# TODO: compare with GRU (fewer params, sometimes faster)
# TODO: add attention mechanism over LSTM outputs
