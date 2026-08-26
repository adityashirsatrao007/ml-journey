"""
word2vec.py — skip-gram with negative sampling from scratch
trains on a small inline corpus

the "magic" of word2vec: similar words end up close in vector space.
e.g. "king" - "man" + "woman" ≈ "queen" (the classic example)

negative sampling is what makes this actually trainable.
without it, you'd need softmax over the entire vocab which is O(vocab_size) per step.
"""

import numpy as np
from collections import Counter


class Word2VecSkipGram:
    """skip-gram word2vec with negative sampling"""

    def __init__(self, vocab_size, embedding_dim=10, learning_rate=0.01):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.lr = learning_rate

        # two embedding matrices: input (center words) and output (context words)
        # the input matrix IS the embeddings we care about at the end
        self.W_in = np.random.randn(vocab_size, embedding_dim) * 0.01
        self.W_out = np.random.randn(vocab_size, embedding_dim) * 0.01

        # weird shape debugging print — these matrices are what get trained
        # print(f"  W_in shape: {self.W_in.shape}, W_out shape: {self.W_out.shape}")

    def sigmoid(self, x):
        """numerically stable sigmoid"""
        return np.where(
            x >= 0,
            1 / (1 + np.exp(-x)),
            np.exp(x) / (1 + np.exp(x))
        )

    def get_negative_samples(self, target, k=5):
        """sample K words that are NOT the target. this is the "negative" in negative sampling."""
        negatives = []
        while len(negatives) < k:
            # crude but works for small vocab. real impls use unigram distribution.
            sample = np.random.randint(0, self.vocab_size)
            if sample != target:
                negatives.append(sample)
        return np.array(negatives)

    def train_pair(self, center_idx, context_idx, k=5):
        """train on one (center, context) pair"""
        # forward pass
        h = self.W_in[center_idx]  # center word embedding

        # positive sample
        pos_score = sigmoid(self.W_out[context_idx] @ h)

        # negative samples
        neg_indices = self.get_negative_samples(context_idx, k)
        neg_scores = sigmoid(-self.W_out[neg_indices] @ h)

        # loss: -log(sigmoid(pos)) - sum(log(sigmoid(-neg)))
        # TODO: print loss values to see if training is working
        loss = -np.log(pos_score + 1e-8) - np.sum(np.log(neg_scores + 1e-8))

        # backward pass
        # gradient for W_out[context_idx] (positive)
        grad_out_pos = (pos_score - 1) * h
        # gradient for W_out[neg_indices] (negatives)
        grad_out_neg = (1 - neg_scores)[:, np.newaxis] * h

        # gradient for W_in[center_idx]
        grad_in = (pos_score - 1) * self.W_out[context_idx] + \
                  ((1 - neg_scores)[:, np.newaxis] * self.W_out[neg_indices]).sum(axis=0)

        # update weights
        self.W_in[center_idx] -= self.lr * grad_in
        self.W_out[context_idx] -= self.lr * grad_out_pos
        self.W_out[neg_indices] -= self.lr * grad_out_neg

        return loss

    def get_embedding(self, word_idx):
        """get the learned embedding for a word (this is what you actually want from word2vec)"""
        return self.W_in[word_idx]


def build_training_data(tokenized_corpus, window_size=2):
    """generate (center, context) pairs from tokenized text"""
    pairs = []
    for sentence in tokenized_corpus:
        for i, center in enumerate(sentence):
            # context window: words within `window_size` positions
            for j in range(max(0, i - window_size), min(len(sentence), i + window_size + 1)):
                if j != i:
                    pairs.append((center, sentence[j]))
    return pairs


# --- demo with tiny corpus ---

if __name__ == "__main__":
    # tiny corpus — enough to see the concept but runs in seconds
    corpus = [
        ["the", "king", "sat", "on", "the", "throne"],
        ["the", "queen", "sat", "on", "the", "throne"],
        ["the", "king", "loved", "the", "queen"],
        ["the", "queen", "loved", "the", "king"],
        ["a", "man", "walked", "in", "the", "park"],
        ["a", "woman", "walked", "in", "the", "garden"],
        ["the", "man", "played", "with", "the", "ball"],
        ["the", "woman", "read", "a", "book"],
    ]

    # build vocabulary
    all_words = list(set(word for sentence in corpus for word in sentence))
    word_to_idx = {w: i for i, w in enumerate(all_words)}
    idx_to_word = {i: w for i, w in enumerate(all_words)}
    vocab_size = len(all_words)

    print(f"vocab ({vocab_size} words): {all_words}")
    print(f"word_to_idx: {word_to_idx}")

    # convert corpus to indices
    indexed_corpus = [[word_to_idx[w] for w in sentence] for sentence in corpus]

    # generate training pairs
    pairs = build_training_data(indexed_corpus, window_size=2)
    print(f"\ntraining pairs: {len(pairs)}")
    print(f"first 5 pairs: {[(idx_to_word[c], idx_to_word[ctx]) for c, ctx in pairs[:5]]}")

    # train
    print("\n=== training ===")
    model = Word2VecSkipGram(vocab_size, embedding_dim=10, learning_rate=0.05)
    epochs = 200
    for epoch in range(epochs):
        total_loss = 0
        np.random.shuffle(pairs)  # shuffle each epoch
        for center, context in pairs:
            loss = model.train_pair(center, context, k=3)
            total_loss += loss

        if (epoch + 1) % 50 == 0:
            avg_loss = total_loss / len(pairs)
            print(f"  epoch {epoch + 1}/{epochs}, avg loss: {avg_loss:.4f}")

    # check learned embeddings
    print("\n=== learned embeddings (first 5 dimensions) ===")
    for word in ["king", "queen", "man", "woman", "cat", "dog"]:
        if word in word_to_idx:
            emb = model.get_embedding(word_to_idx[word])
            print(f"  {word}: {emb[:5].round(3)}")

    # cosine similarity check — similar words should be closer
    def cosine_sim(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)

    print("\n=== cosine similarities ===")
    pairs_to_check = [("king", "queen"), ("man", "woman"), ("king", "cat"), ("man", "ball")]
    for w1, w2 in pairs_to_check:
        if w1 in word_to_idx and w2 in word_to_idx:
            sim = cosine_sim(
                model.get_embedding(word_to_idx[w1]),
                model.get_embedding(word_to_idx[w2])
            )
            print(f"  {w1} <-> {w2}: {sim:.4f}")

    # TODO: visualize embeddings with matplotlib/tsne
    # TODO: implement CBOW mode
    print("\n  training done. embeddings are in model.W_in")
    print("  the output matrix (W_out) is usually discarded after training")
