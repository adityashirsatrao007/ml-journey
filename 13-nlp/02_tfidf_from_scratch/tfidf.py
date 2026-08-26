"""
tfidf.py — TF-IDF from scratch with numpy
no sklearn shortcuts, just matrix math

protip: if your TF-IDF scores look weird, check if you're normalizing.
took me 2 hours to figure that out.
"""

import numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer


class TFIDFFromScratch:
    """numpy-based TF-IDF vectorizer. not production-ready but good for learning."""

    def __init__(self):
        self.vocab = {}
        self.idf = None

    def _tokenize(self, text):
        """basic tokenization. TODO: support custom tokenizers."""
        return text.lower().split()

    def fit(self, documents):
        """build vocabulary and compute IDF from training docs"""
        tokenized_docs = [self._tokenize(doc) for doc in documents]

        # build vocab — map word to index
        all_words = set(word for doc in tokenized_docs for word in doc)
        self.vocab = {word: idx for idx, word in enumerate(sorted(all_words))}

        N = len(documents)
        self.idf = np.zeros(len(self.vocab))

        for word, idx in self.vocab.items():
            doc_count = sum(1 for doc in tokenized_docs if word in doc)
            # smoothed IDF: log(N / (1 + df)) + 1
            self.idf[idx] = np.log((N + 1) / (doc_count + 1)) + 1

        print(f"  vocab size: {len(self.vocab)}")
        print(f"  IDF range: [{self.idf.min():.3f}, {self.idf.max():.3f}]")
        return self

    def transform(self, documents):
        """convert documents to TF-IDF matrix"""
        tokenized_docs = [self._tokenize(doc) for doc in documents]
        n_docs = len(tokenized_docs)
        n_vocab = len(self.vocab)
        tfidf_matrix = np.zeros((n_docs, n_vocab))

        for i, doc in enumerate(tokenized_docs):
            word_counts = Counter(doc)
            total = len(doc)

            for word, count in word_counts.items():
                if word in self.vocab:
                    tf = count / total  # term frequency
                    tfidf_matrix[i, self.vocab[word]] = tf * self.idf[self.vocab[word]]

        # L2 normalization (this is what sklearn does by default)
        norms = np.linalg.norm(tfidf_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1  # avoid division by zero for empty docs
        tfidf_matrix = tfidf_matrix / norms

        return tfidf_matrix

    def fit_transform(self, documents):
        return self.fit(documents).transform(documents)

    def get_top_words(self, tfidf_row, n=5):
        """get top N words for a single document by TF-IDF score"""
        indices = tfidf_row.argsort()[::-1][:n]
        idx_to_word = {v: k for k, v in self.vocab.items()}
        return [(idx_to_word[idx], tfidf_row[idx]) for idx in indices]


# --- demo ---

if __name__ == "__main__":
    corpus = [
        "the cat sat on the mat",
        "the dog played in the park",
        "machine learning is fun machine learning is useful",
        "deep learning uses neural networks for deep learning tasks",
    ]

    print("=== my TF-IDF implementation ===")
    my_tfidf = TFIDFFromScratch()
    my_matrix = my_tfidf.fit_transform(corpus)

    for i in range(len(corpus)):
        top = my_tfidf.get_top_words(my_matrix[i], n=3)
        print(f"  doc {i}: {top}")

    print(f"\n  matrix shape: {my_matrix.shape}")

    print("\n=== sklearn TF-IDF ===")
    vectorizer = TfidfVectorizer()
    sklearn_matrix = vectorizer.fit_transform(corpus).toarray()
    feature_names = vectorizer.get_feature_names_out()

    for i in range(len(corpus)):
        top_idx = sklearn_matrix[i].argsort()[::-1][:3]
        top = [(feature_names[j], sklearn_matrix[i][j]) for j in top_idx]
        print(f"  doc {i}: {top}")

    print(f"  sklearn matrix shape: {sklearn_matrix.shape}")

    # compare — the values won't match exactly due to tokenization differences
    # but the relative rankings should be similar
    print("\n=== quick comparison ===")
    print("  (scores differ slightly due to tokenization — sklearn handles edge cases better)")
    cosine_sim = np.dot(my_matrix[0], my_matrix[1])
    print(f"  my cosine sim (doc 0 vs 1): {cosine_sim:.4f}")

    sklearn_sim = np.dot(sklearn_matrix[0], sklearn_matrix[1])
    print(f"  sklearn cosine sim (doc 0 vs 1): {sklearn_sim:.4f}")
