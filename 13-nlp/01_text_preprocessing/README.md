# 01 — Text Preprocessing

the stuff nobody warns you about in ML tutorials. cleaning raw text takes longer than building the actual model half the time.

## What's covered

- **Tokenization** — splitting text into words/tokens
- **Stopwords removal** — filtering out "the", "is", "a" etc.
- **Stemming** — crude chopping ("running" → "run", "better" → "good" sort of)
- **Lemmatization** — smarter stemming using word dictionaries
- **TF-IDF from scratch** — manual implementation to understand what sklearn hides

## Dependencies

```bash
pip install nltk scikit-learn numpy
```

## Notes

run `python text_preprocessing.py` — downloads NLTK data on first run (punkt, stopwords, wordnet).

took me way too long to realize stemming and lemmatization give different results. stemming is faster but messier.
