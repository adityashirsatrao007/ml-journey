# 01 - Transformer from Scratch

implementing the transformer architecture from the "attention is all you need" paper, purely in PyTorch.

## what's in here

- **Positional Encoding** — sinusoidal PE as described in the original paper
- **Multi-Head Attention** — scaled dot-product attention with multiple heads
- **Feedforward Network** — 2-layer MLP with ReLU
- **Transformer Block** — attention + FFN + residual connections + layer norm
- **MiniTransformer** — full model with embedding + N blocks + output head

## key concepts

- self-attention lets each token attend to every other token
- multi-head attention splits the representation into parallel subspaces
- residual connections + layer norm stabilize training
- positional encoding adds sequence order information (transformers have no recurrence)

## usage

```bash
python transformer.py
```

## what i learned

the attention mechanism took the longest to understand. the scaling factor (sqrt(d_k)) prevents dot products from growing too large with dimension. residual connections are critical — without them, gradients vanish in deep networks.

## TODOs

- [ ] pre-norm vs post-norm comparison
- [ ] causal masking for autoregressive generation
- [ ] rotary positional encoding (RoPE) — used in LLaMA
- [ ] flash attention implementation
- [ ] train on wikitext-2 and measure perplexity
