"""
text_preprocessing.py — the boring but essential stuff
tokenization, stopwords, stemming, lemmatization, and TF-IDF from scratch

if you skip this and jump straight to BERT, you'll hate yourself later.
ask me how i know.
"""

import re
import math
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from collections import Counter

# download NLTK data (only needed first time)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)


def simple_tokenize(text):
    """basic whitespace + regex tokenizer. not perfect but gets the job done."""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # remove punctuation
    tokens = text.split()
    return tokens


def remove_stopwords(tokens, extra_stops=None):
    """remove common words that don't add meaning"""
    stop_words = set(stopwords.words('english'))
    if extra_stops:
        stop_words.update(extra_stops)
    return [t for t in tokens if t not in stop_words]


def stem_tokens(tokens):
    """portert stemmer — fast but sometimes produces nonsense words"""
    ps = PorterStemmer()
    return [ps.stem(t) for t in tokens]


def lemmatize_tokens(tokens):
    """wordnet lemmatizer — slower but more accurate. needs POS tags to be really good."""
    lemmatizer = WordNetLemmatizer()
    # TODO: add POS tagging for better lemmatization
    return [lemmatizer.lemmatize(t) for t in tokens]


def compute_tf(doc):
    """term frequency: how often does a word appear in this doc?"""
    word_counts = Counter(doc)
    total_words = len(doc)
    return {word: count / total_words for word, count in word_counts.items()}


def compute_idf(documents):
    """inverse document frequency: how rare is a word across all docs?"""
    N = len(documents)
    idf = {}
    all_words = set(word for doc in documents for word in doc)

    for word in all_words:
        # count how many docs contain this word
        doc_count = sum(1 for doc in documents if word in doc)
        # smooth idf so we don't divide by zero
        idf[word] = math.log((N + 1) / (doc_count + 1)) + 1
        # weird shape debugging print below — the +1 smoothing matters way more than i expected
        # print(f"  '{word}': {doc_count}/{N} docs -> idf={idf[word]:.3f}")

    return idf


def compute_tfidf(doc, idf):
    """tf-idf score for each word in a single doc"""
    tf = compute_tf(doc)
    return {word: tf_val * idf.get(word, 0) for word, tf_val in tf.items()}


def tfidf_from_scratch(documents):
    """
    build a full tf-idf matrix from a list of tokenized documents
    returns: list of dicts {word: tfidf_score}
    """
    idf = compute_idf(documents)
    tfidf_docs = []
    for i, doc in enumerate(documents):
        scores = compute_tfidf(doc, idf)
        tfidf_docs.append(scores)
        # debug: print top 3 words per doc
        top3 = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
        print(f"  doc {i} top 3: {top3}")

    return tfidf_docs


# --- main demo ---

if __name__ == "__main__":
    sample_docs = [
        "The cat sat on the mat and looked at the bird.",
        "Machine learning is amazing but the math part is confusing sometimes.",
        "I love training neural networks but debugging them is painful.",
        "The quick brown fox jumps over the lazy dog.",
    ]

    print("=== raw text ===")
    for i, doc in enumerate(sample_docs):
        print(f"  doc {i}: {doc}")

    # step 1: tokenize
    tokenized = [simple_tokenize(doc) for doc in sample_docs]
    print("\n=== after tokenization ===")
    for i, tokens in enumerate(tokenized):
        print(f"  doc {i}: {tokens}")

    # step 2: remove stopwords
    filtered = [remove_stopwords(t) for t in tokenized]
    print("\n=== after stopword removal ===")
    for i, tokens in enumerate(filtered):
        print(f"  doc {i}: {tokens}")

    # step 3: stemming vs lemmatization
    stemmed = [stem_tokens(t) for t in filtered]
    lemmatized = [lemmatize_tokens(t) for t in filtered]

    print("\n=== stemming vs lemmatization ===")
    for i in range(len(filtered)):
        print(f"  doc {i} stemmed:     {stemmed[i]}")
        print(f"  doc {i} lemmatized:  {lemmatized[i]}")

    # step 4: TF-IDF from scratch
    print("\n=== TF-IDF from scratch ===")
    tfidf_scores = tfidf_from_scratch(filtered)

    # quick comparison with sklearn
    print("\n=== sklearn TF-IDF comparison ===")
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer()
    sklearn_tfidf = vectorizer.fit_transform(sample_docs)
    feature_names = vectorizer.get_feature_names_out()

    for i in range(len(sample_docs)):
        row = sklearn_tfidf[i].toarray().flatten()
        top_indices = row.argsort()[-3:][::-1]
        top_words = [(feature_names[j], row[j]) for j in top_indices]
        print(f"  doc {i} sklearn top 3: {top_words}")

    # shape check — this is where things usually go wrong
    print(f"\n  sklearn matrix shape: {sklearn_tfidf.shape}")
    print("  my scratch version doesn't have a clean matrix shape lol")
    print("  TODO: make tfidf_from_scratch return a proper matrix instead of dicts")
