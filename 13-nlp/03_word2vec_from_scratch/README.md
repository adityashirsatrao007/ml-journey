# 03 — Word2Vec from Scratch

skip-gram with negative sampling. trains on a tiny corpus so it runs fast, but the logic is the same as the real thing.

## What's covered

- Skip-gram architecture: predict context words from a center word
- Negative sampling: instead of softmax over entire vocab, sample K negatives
- Training loop with vanilla gradient descent
- Visualize learned embeddings (optional, needs matplotlib)

## Dependencies

```bash
pip install numpy
# optional: pip install matplotlib (for visualization)
```

## Notes

the key insight with Word2Vec is that you don't actually need the trained model for anything — you want the learned weight matrix (the embeddings). that's the whole point.

negative sampling makes this trainable. without it you'd softmax over the entire vocabulary which is insane for large corpuses.

TODO: add CBOW mode (predict center word from context instead of other way around)
