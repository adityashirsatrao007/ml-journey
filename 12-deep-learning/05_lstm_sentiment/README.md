# LSTM for Sentiment Analysis

simple LSTM model for sentiment classification using PyTorch. sequence modeling is a different beast compared to image stuff.

## what it does

- Embedding -> LSTM -> FC for binary sentiment
- trains on a synthetic dataset (or IMDB if you swap it in)
- shows how LSTMs handle sequential data
- prints predictions so you can see what it learned

## how to run

```bash
pip install torch
python lstm.py
```

## what i learned

- LSTMs have gates (forget, input, output) - it's confusing at first
- hidden state is the "memory" that carries through the sequence
- packing sequences helps with variable-length inputs
- for real tasks, you'd use pretrained embeddings (GloVe, etc.)

TODO: use real IMDB dataset, add bidirectional LSTM, try GRU comparison
