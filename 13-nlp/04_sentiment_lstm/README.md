# 04 — Sentiment LSTM

PyTorch LSTM for binary sentiment classification. creates a small sample dataset inline so you don't need to download anything.

## What's covered

- Text to integer sequence encoding
- LSTM model with embedding layer
- Training loop with binary cross-entropy
- Basic accuracy evaluation

## Dependencies

```bash
pip install torch numpy
```

## Notes

LSTMs were the go-to for sequence tasks before transformers came along. they still work fine for simple tasks and are way faster to train.

the dataset is hardcoded in the file — 20 positive/negative movie review snippets. real datasets are way bigger obviously but this is enough to see the model learn.

biggest gotcha I hit: padding sequences to the same length. forgot that and got cryptic shape errors for like an hour.
