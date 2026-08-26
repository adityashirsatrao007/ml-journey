# 02 — TF-IDF from Scratch

proper numpy-only TF-IDF implementation. the previous file had it as a side quest, this one actually does it right.

## What's covered

- Term frequency computation (raw count + normalization)
- Inverse document frequency with smoothing
- Full TF-IDF matrix using numpy
- Side-by-side comparison with sklearn's TfidfVectorizer

## Dependencies

```bash
pip install numpy scikit-learn
```

## Notes

sklearn's TF-IDF uses L2 normalization by default. my version does too now (added it after debugging for 20 mins wondering why scores didn't match).

TF-IDF is still useful for document similarity and keyword extraction. transformers replaced it for most deep learning tasks though.
