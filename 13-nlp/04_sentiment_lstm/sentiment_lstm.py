"""
sentiment_lstm.py — LSTM for sentiment analysis from scratch
tiny inline dataset, no external downloads needed

LSTMs handle variable-length sequences better than vanilla RNNs
because of the cell state (the "memory highway").

biggest gotcha: padding sequences to equal length. forgot that once
and spent an hour debugging shape errors.
"""

import torch
import torch.nn as nn
import numpy as np

# --- tiny dataset (inline, no downloads) ---

POSITIVE_REVIEWS = [
    "this movie was absolutely wonderful and amazing",
    "i loved every minute of this fantastic film",
    "great acting and a beautiful story truly enjoyed it",
    "one of the best movies i have ever seen loved it",
    "brilliant performances and a heartwarming ending",
    "incredible cinematography and a gripping plot",
    "this was a delightful and charming movie experience",
    "the director did an outstanding job with this masterpiece",
    "i was deeply moved by this wonderful and touching story",
    "absolutely loved the characters and the brilliant writing",
]

NEGATIVE_REVIEWS = [
    "this was the worst movie i have ever seen terrible",
    "i hated this awful film it was so boring and dull",
    "terrible acting and a nonsensical plot waste of time",
    "i could not finish this horrible disaster of a movie",
    "badly written and poorly directed total disappointment",
    "the worst acting i have ever witnessed in a film",
    "this was a painful and tedious experience never again",
    "nothing about this movie worked for me at all",
    "i regret wasting two hours on this awful terrible film",
    "dreadful script and lifeless performances throughout",
]


def build_vocab(texts):
    """build word-to-index mapping from list of texts"""
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for text in texts:
        for word in text.split():
            if word not in vocab:
                vocab[word] = len(vocab)
    return vocab


def encode_text(text, vocab, max_len):
    """convert text to padded integer sequence"""
    tokens = text.split()
    encoded = [vocab.get(w, vocab["<UNK>"]) for w in tokens]
    # pad or truncate to max_len
    if len(encoded) < max_len:
        encoded += [vocab["<PAD>"]] * (max_len - len(encoded))
    else:
        encoded = encoded[:max_len]
    return encoded


class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=16, hidden_dim=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, num_layers=1)
        self.fc = nn.Linear(hidden_dim, 1)
        # TODO: add dropout for regularization

    def forward(self, x):
        embeds = self.embedding(x)
        # LSTM output: (batch, seq_len, hidden_dim)
        lstm_out, (hidden, cell) = self.lstm(embeds)
        # use the last hidden state
        last_hidden = lstm_out[:, -1, :]  # shape: (batch, hidden_dim)
        output = self.fc(last_hidden)
        return torch.sigmoid(output).squeeze(-1)


# --- training ---

def train_model():
    print("preparing data...")

    all_texts = POSITIVE_REVIEWS + NEGATIVE_REVIEWS
    labels = np.array([1] * len(POSITIVE_REVIEWS) + [0] * len(NEGATIVE_REVIEWS))

    vocab = build_vocab(all_texts)
    max_len = max(len(t.split()) for t in all_texts)

    print(f"  vocab size: {len(vocab)}")
    print(f"  max sequence length: {max_len}")
    print(f"  total samples: {len(all_texts)} (pos: {len(POSITIVE_REVIEWS)}, neg: {len(NEGATIVE_REVIEWS)})")

    # encode all texts
    X = np.array([encode_text(t, vocab, max_len) for t in all_texts])
    y = labels.astype(np.float32)

    # convert to tensors
    X_tensor = torch.LongTensor(X)
    y_tensor = torch.FloatTensor(y)

    # shuffle
    perm = torch.randperm(len(X_tensor))
    X_tensor = X_tensor[perm]
    y_tensor = y_tensor[perm]

    # build model
    model = SentimentLSTM(len(vocab), embed_dim=16, hidden_dim=32)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print(f"\n  model architecture:")
    print(f"  {model}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  total parameters: {total_params}")

    # train
    print("\n=== training ===")
    epochs = 100
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        output = model(X_tensor)
        loss = criterion(output, y_tensor)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 20 == 0:
            preds = (output > 0.5).float()
            acc = (preds == y_tensor).float().mean()
            print(f"  epoch {epoch + 1:3d}/{epochs} | loss: {loss.item():.4f} | acc: {acc.item():.4f}")

    # evaluate
    print("\n=== evaluation ===")
    model.eval()
    with torch.no_grad():
        output = model(X_tensor)
        preds = (output > 0.5).float()
        acc = (preds == y_tensor).float().mean()
        print(f"  final accuracy: {acc.item():.4f}")

    # test on a few examples
    test_sentences = [
        "this movie was great and wonderful",
        "i hated this terrible awful film",
        "brilliant acting and beautiful story",
        "worst movie ever boring and dull",
    ]

    print("\n=== predictions on test sentences ===")
    for sent in test_sentences:
        encoded = encode_text(sent, vocab, max_len)
        tensor = torch.LongTensor([encoded])
        with torch.no_grad():
            pred = model(tensor).item()
        label = "positive" if pred > 0.5 else "negative"
        print(f"  '{sent}' -> {label} ({pred:.4f})")

    return model, vocab


if __name__ == "__main__":
    model, vocab = train_model()

    # shape debugging
    # print("\n  embedding weight shape:", model.embedding.weight.shape)
    # TODO: try adding more layers, dropout, different hidden dims
    # TODO: add a proper train/test split
