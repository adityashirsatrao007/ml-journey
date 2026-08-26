# 02 - Mini GPT

character-level GPT trained on a small text corpus. generates Shakespeare-ish text after training.

## what's in here

- **CharGPT** — simple transformer decoder with token + position embeddings
- **autoregressive generation** — generate text one character at a time
- **batch training** — random sampling from training data

## how it works

1. convert text to character-level token indices
2. train the model to predict the next character given all previous characters
3. generate new text by sampling from the model autoregressively

## usage

```bash
python mini_gpt.py
```

## what i learned

character-level GPT is the simplest way to understand how language models work. the model learns spelling, grammar, and even some style from just a small corpus. the causal mask is the key difference between GPT (decoder-only) and BERT (bidirectional).

## TODOs

- [ ] switch to BPE tokenization (tiktoken)
- [ ] train on full shakespeare dataset (~1MB)
- [ ] add learning rate warmup + cosine decay
- [ ] implement flash attention for speedup
- [ ] add top-k and nucleus (top-p) sampling
